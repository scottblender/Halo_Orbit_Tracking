"""Compact course-style figures and decisions for rolling cost forecasts."""
import matplotlib.pyplot as plt
import numpy as np

from . import cost_forecast as cf
from .lso_course_plots import FIGURE_STYLE
from .lso_report_plots import BLUE, GREEN, RED, finish
from .stationkeeping_diagnostics import stationarity, welch_bundle


@plt.rc_context(FIGURE_STYLE)
def feature_moments(records, out):
    x = np.stack([r['x'] for r in records])
    time = records[0]['start']
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    fig, axes = plt.subplots(4, 3, figsize=(11, 8.8), sharex=True)
    rows = []
    order = (6, 7, 8, 9, *range(6), 10)
    adf_all, kpss_any = [], []
    for ax, j in zip(axes.flat, order):
        name = cf.FEATURES[j]
        ax.plot(time, mean[:, j], color=BLUE, label='Mean')
        ax.fill_between(time, mean[:, j]-sd[:, j], mean[:, j]+sd[:, j],
                        color=BLUE, alpha=.16, label='Mean ± 1 SD')
        ax.set_title(name)
        if j in (8, 9):
            rows.append((name, 'Deterministic phase cycle', 'Deterministic phase cycle', '—'))
        else:
            scores = [stationarity(row[:, j], name) for row in x
                      if np.ptp(row[:, j]) > 1e-12]
            k = sum(r['kpss_p'] < .05 for r in scores)
            a = sum(r['adf_p'] < .05 for r in scores)
            n = len(scores)
            if not n:
                rows.append((name, 'No nonconstant records', 'No nonconstant records', '—'))
                continue
            both = sum(r['adf_p'] < .05 and r['kpss_p'] >= .05 for r in scores)
            rows.append((name, f'{a}/{n} reject a unit root',
                         f'{k}/{n} reject level stationarity',
                         f'{both}/{n} support level stationarity'))
            if a == n:
                adf_all.append(name)
            if k:
                kpss_any.append(name)
    axes.flat[-1].axis('off')
    axes.flat[0].legend(frameon=False, fontsize=8, loc='best')
    for j in (8, 9, 10):
        axes.flat[j].set_xlabel('Elapsed time [day]')
    adf_result = ('ADF rejects a unit root in every rollout for ' + ', '.join(adf_all) + '.'
                  if adf_all else 'No stochastic feature rejects a unit root in every rollout.')
    kpss_result = ('KPSS rejects level stationarity in at least one rollout for ' +
                   ', '.join(kpss_any) + '.' if kpss_any else
                   'KPSS gives no rejections for the observed stochastic features.')
    finish(fig, out, 'cost_feature_moments',
           'Show the across-rollout mean and spread for every candidate at each forecast day.',
           f'{adf_result} {kpss_result} The phase coordinates cycle by construction.')
    return rows


@plt.rc_context(FIGURE_STYLE)
def spectral_screen(records, out):
    """Daily paired PSD and coherence for each candidate feature."""
    daily = [cf.window_data(z, 1) for z in records]
    x = np.stack([z[1] for z in daily])
    y = np.stack([z[2] for z in daily])[..., None]
    specs = [welch_bundle(x[..., j:j+1], y, 1., 32) for j in range(x.shape[-1])]
    f = specs[0]['f'][1:]
    normalized = []
    for values in [specs[0]['syy'][1:, 0], *[q['suu'][1:, 0] for q in specs]]:
        normalized.append(values/max(values.max(), np.finfo(float).tiny))
    coherence = np.stack([q['coherence'][1:, 0, 0] for q in specs])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5))
    for ax, values, names, label in (
        (axes[0], normalized, ('Executed daily Δv', *cf.FEATURES), 'PSD / row peak'),
        (axes[1], coherence, cf.FEATURES, 'Magnitude-squared coherence'),
    ):
        im = ax.imshow(values, aspect='auto', vmin=0, vmax=1, cmap='Blues')
        ax.set(yticks=range(len(names)), yticklabels=names, title=label,
               xticks=[0, 3, 7, 11, 15], xticklabels=[f'{f[i]:.2f}' for i in [0,3,7,11,15]],
               xlabel='Frequency [cycles/day]')
        fig.colorbar(im, ax=ax, shrink=.8, pad=.02)
    counts = (coherence >= .8).sum(axis=1)
    hits = ', '.join(f'{name} ({n})' for name,n in zip(cf.FEATURES, counts) if n)
    finish(fig, out, 'cost_welch_screen',
           'Compare each feature with executed daily burn cost, including days with zero cost.',
           (f'Bins reaching the 0.8 screen: {hits}.' if hits else 'No feature reaches the 0.8 screen.') +
           ' The estimates pool orbital phases and describe association with daily cost.')


@plt.rc_context(FIGURE_STYLE)
def causal_ccfs(training, test, horizon, out):
    observed = [(x, y) for _, x, y, _ in (cf.window_data(z, horizon) for z in training)]
    errors = [(r['x'], r['actual']-r['predicted']) for r in test]
    raw, residual = (cf.correlations(group) for group in (observed, errors))
    fig, axes = plt.subplots(4, 3, figsize=(11, 8.3), sharex=True, sharey=True)
    lags = np.arange(raw.shape[1])
    for ax, name, y, e in zip(axes.flat, cf.FEATURES, raw, residual):
        ax.axhline(0, color='.62', lw=.7)
        for offset, values, color, label in (
            (-.15, y, BLUE, 'Training · realized cost'), (.15, e, RED, 'Test · forecast error'),
        ):
            ax.vlines(lags+offset, 0, values, color=color, lw=.8)
            ax.plot(lags+offset, values, '.', ms=3, color=color, label=label)
        ax.set(title=name, xticks=[0, 5, 10, 15], ylim=(-1, 1))
    axes.flat[-1].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, frameon=False, loc='center left', fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel('Correlation')
    for ax in axes[-1, :2]:
        ax.set_xlabel('Feature lead [days]')
    axes[2, 2].tick_params(labelbottom=True)
    axes[2, 2].set_xlabel('Feature lead [days]')
    before = np.nanmax(abs(raw), axis=1)
    after = np.nanmax(abs(residual), axis=1)
    top, leftover = int(np.nanargmax(before)), int(np.nanargmax(after))
    finish(fig, out, 'cost_input_residual_ccf',
           f'Read each row at leads of 0–15 days for the {horizon}-day target. Every pair stays within its rollout.',
           f'The largest input–cost association is {cf.FEATURES[top]} (|r|={before[top]:.2f}). '
           f'The largest remaining input–error association is {cf.FEATURES[leftover]} '
           f'(|r|={after[leftover]:.2f}). The windows overlap, so these are descriptive associations.')
    return [(name, int(np.nanargmax(abs(r))), f'{r[np.nanargmax(abs(r))]:.2f}',
             int(np.nanargmax(abs(e))), f'{e[np.nanargmax(abs(e))]:.2f}')
            for name, r, e in zip(cf.FEATURES, raw, residual)
            if np.isfinite(r).any() and np.isfinite(e).any()]


@plt.rc_context(FIGURE_STYLE)
def forecast_validation(test, baseline, out):
    actual = np.concatenate([r['actual'] for r in test])
    prediction = np.concatenate([r['predicted'] for r in test])
    outside = np.concatenate([r['outside'] for r in test])
    interval = np.concatenate([r['interval'] for r in test])
    errors = actual-prediction
    ref_error = np.concatenate([r['actual']-r['predicted'] for r in baseline])
    coverage = np.mean((actual >= interval[:,0]) & (actual <= interval[:,1]))
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    lim = 1.03*max(actual.max(), prediction.max(), interval.max())
    ax.plot([0,lim], [0,lim], color='.55', lw=.9, label='Equal cost')
    for bad, color, label in ((False, BLUE, 'Inside corridor'), (True, RED, 'Corridor violation')):
        use = outside == bad
        if use.any():
            ax.scatter(actual[use], prediction[use], s=12, alpha=.52, color=color, label=label)
    ax.set(xlabel='Realized window Δv [m/s]', ylabel='Predicted window Δv [m/s]',
           xlim=(0,lim), ylim=(0,lim), aspect='equal')
    ax.legend(frameon=False, fontsize=8)
    finish(fig, out, 'heldout_window_cost',
           'Compare forecast and realized window cost for the held-out rollouts.',
           f'Test MAE is {np.mean(abs(errors)):.3f} m/s versus {np.mean(abs(ref_error)):.3f} m/s for '
           f'the constant budget. The nominal 90% validation-error intervals cover {coverage:.0%} '
           f'of the held-out windows. {np.count_nonzero(outside)} test windows contain a sampled corridor violation.')


@plt.rc_context(FIGURE_STYLE)
def annual_cost(years, test, limits, out):
    fig, (position, velocity, cost) = plt.subplots(3, 1, figsize=(9, 7.4), sharex=True)
    seeds = {int(record['seed']): record for record in test}
    peak_values = []
    for year, color in zip(years, plt.cm.viridis(np.linspace(.1, .77, len(years)))):
        day, seed = year['days'], year['seed']
        record = seeds[seed]
        peaks = record['corridor_peaks']
        peak_values.append(peaks.max(axis=0))
        for j, ax in enumerate((position, velocity)):
            ax.stairs(peaks[:, j], record['corridor_edges'], baseline=None,
                      color=color, lw=.9, label=f'Seed {seed}')
            if year['first_exit'] is not None:
                ax.axvline(year['first_exit'], color=color, lw=.7, ls=':')
        cost.plot(day, year['actual'], color=color)
        cost.plot(day, year['predicted'], color=color, ls='--')
    for ax, limit, label, unit in zip((position, velocity), limits,
                                    ('Position departure', 'Velocity departure'), ('km', 'm/s')):
        ax.axhline(limit, color=RED, lw=1., ls='--')
        ax.set(ylabel=f'{label} [{unit}]', ylim=(0, max(1.12*limit, ax.get_ylim()[1])))
        ax.annotate(f'{limit:g} {unit} limit', (1, limit), xycoords=('axes fraction', 'data'),
                    xytext=(-4, 4), textcoords='offset points', ha='right', color=RED, fontsize=8)
    position.legend(frameon=False, fontsize=8, ncol=len(years), loc='lower left',
                    bbox_to_anchor=(0, 1.01))
    position.set_title('Controlled NRHO departure · daily peaks over the full year', pad=25)
    cost.set(xlabel='Elapsed time [day]', ylabel='Cumulative Δv [m/s]',
             xlim=(0, years[0]['days'][-1]))
    cost.plot([], [], color='.3', label='Realized Δv')
    cost.plot([], [], color='.3', ls='--', label='Rolling forecast')
    cost.legend(frameon=False, fontsize=8, loc='upper left')
    errors = [abs(y['actual'][-1]-y['predicted'][-1]) for y in years]
    inside = sum(y['first_exit'] is None for y in years)
    peak_pos, peak_vel = np.max(peak_values, axis=0)
    finish(fig, out, 'annual_rolling_cost',
           'Show the daily peaks of the simulated position and velocity departures and the cumulative Δv on a common year-long axis.',
           f'{inside} of {len(years)} controlled rollouts stay inside both sampled limits. The largest '
           f'departures are {peak_pos:.2f} km and {peak_vel:.4f} m/s. Mean absolute annual Δv error '
           f'is {np.mean(errors):.3f} m/s.')
    return [(y['seed'], f'{y["actual"][-1]:.3f}', f'{y["predicted"][-1]:.3f}',
             f'{p[0]:.2f}', f'{p[1]:.4f}',
             'Stayed inside' if y['first_exit'] is None else f'{y["first_exit"]:.1f} day exit')
            for y,p in zip(years, peak_values)]


@plt.rc_context(FIGURE_STYLE)
def forecast_diagram(out):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    for x, y, label in (
        (.10,.67,'Nonlinear NRHO\n+ commanded burns'),
        (.33,.67,'LSO angles\n+ sensor noise'),
        (.57,.67,'Navigation filter\nDeparture, covariance, phase'),
        (.85,.67,'Cost forecast\nNext-window Δv'),
        (.57,.20,'Guidance planner\nExecutes burns'),
        (.85,.20,'Annual backtest\nSum disjoint windows'),
    ):
        ax.text(x,y,label,ha='center',va='center',
                bbox=dict(boxstyle='round,pad=.4',fc='#edf1ff',ec=BLUE))
    for x0,y0,x1,y1 in ((.19,.67,.26,.67),(.405,.67,.437,.67),(.707,.67,.775,.67),
                         (.57,.56,.57,.31),(.85,.56,.85,.31),(.46,.20,.10,.20),
                         (.10,.20,.10,.56)):
        ax.annotate('', xy=(x1,y1), xytext=(x0,y0), arrowprops={'arrowstyle':'->'})
    finish(fig, out, 'rolling_forecast_block_diagram',
           'Separate the control loop from the forecast issued for fuel budgeting.',
           'The navigation filter feeds both branches. Only the planner commands burns. The forecasting branch predicts the cost those commands will accumulate over the next window.')
