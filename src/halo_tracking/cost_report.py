"""Compact course-style figures and decisions for rolling cost forecasts."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import cost_forecast as cf
from .lso_course_plots import FIGURE_STYLE
from .lso_diagnostics import pooled_acf
from .lso_report_plots import BLUE, GREEN, RED, finish
from .stationkeeping_diagnostics import acov, holm, stationarity, welch_bundle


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
            rows.append((name, 'Deterministic phase cycle', 'Deterministic phase cycle', '—', '—', '—'))
        else:
            scores = [stationarity(row[:, j], name) for row in x
                      if np.ptp(row[:, j]) > 1e-12]
            k = sum(r['kpss_p'] < .05 for r in scores)
            a = sum(r['adf_p'] < .05 for r in scores)
            n = len(scores)
            if not n:
                rows.append((name, 'No nonconstant records', 'No nonconstant records', '—', '—', '—'))
                continue
            both = sum(r['adf_p'] < .05 and r['kpss_p'] >= .05 for r in scores)
            rows.append((name, f'{a}/{n} reject a unit root',
                         f'{k}/{n} reject level stationarity',
                         f'{both}/{n} support level stationarity',
                         f'{sum(r["mean_flags"] > 0 for r in scores)}/{n}',
                         f'{sum(r["variance_flags"] > 0 for r in scores)}/{n}'))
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
def feature_acfs(records, out):
    x = np.stack([r['x'] for r in records])
    lags = np.arange(1, 16)
    rho, _ = pooled_acf(x, len(lags))
    fig, axes = plt.subplots(4, 3, figsize=(10, 7), sharex=True, sharey=True)
    for j, ax in enumerate(axes.flat[:-1]):
        ax.axhline(0, color='.55', lw=.7)
        ax.vlines(lags, 0, rho[:, j], color=BLUE, lw=.9)
        ax.plot(lags, rho[:, j], '.', color=BLUE, ms=3)
        ax.set(title=cf.FEATURES[j], ylim=(-1, 1), xticks=[1, 5, 10, 15])
    axes.flat[-1].axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('ACF')
    for ax in (axes[3, 0], axes[3, 1], axes[2, 2]):
        ax.tick_params(labelbottom=True)
        ax.set_xlabel('Lag [days]')
    finish(fig, out, 'cost_feature_acfs',
           'Compare persistence at the same candidate lags used for the budget windows.',
           f'At a five-day lag, position-uncertainty ACF is {rho[4, 6]:.2f} and '
           f'velocity-uncertainty ACF is {rho[4, 7]:.2f}. Phase cycles by construction. '
           'The curves summarize within-rollout pairs. The next step selects lag using forecast error.')


@plt.rc_context(FIGURE_STYLE)
def spectral_screen(records, out):
    """Daily Welch spectra and pairwise frequency-response estimates."""
    daily = [cf.window_data(z, 1) for z in records]
    x = np.stack([z[1] for z in daily])
    y = np.stack([z[2] for z in daily])[..., None]
    specs = [welch_bundle(x[..., j:j+1], y, 1., 32) for j in range(x.shape[-1])]
    f = specs[0]['f'][1:]
    normalized = []
    for values in [specs[0]['syy'][1:, 0], *[q['suu'][1:, 0] for q in specs]]:
        normalized.append(values/max(values.max(), np.finfo(float).tiny))
    coherence = np.stack([q['coherence'][1:, 0, 0] for q in specs])
    scales = x.std(axis=(0, 1))/max(float(y.std()), np.finfo(float).tiny)
    response = np.stack([q['H'][1:, 0, 0] for q in specs])*scales[:, None]
    # Estimate gain in standardized units so rows with different physical units can be compared.
    gain = 20*np.log10(np.maximum(abs(response), 1e-12))
    gain[coherence < .8] = np.nan
    phase = np.where(coherence >= .8, np.angle(response, deg=True), np.nan)
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 8.4))
    for ax, values, names, label, low, high, cmap in (
        (axes[0, 0], normalized, ('Executed daily Δv', *cf.FEATURES), 'Welch PSD / row peak', 0, 1, 'Blues'),
        (axes[0, 1], coherence, cf.FEATURES, 'Magnitude-squared coherence', 0, 1, 'Blues'),
        (axes[1, 0], gain, cf.FEATURES, 'Standardized FRF gain [dB]', -30, 20, 'viridis'),
        (axes[1, 1], phase, cf.FEATURES, 'FRF phase [degrees]', -180, 180, 'twilight'),
    ):
        ax.set_facecolor('#eaeaea')
        im = ax.imshow(values, aspect='auto', vmin=low, vmax=high, cmap=cmap)
        ax.set(yticks=range(len(names)), yticklabels=names, title=label,
               xticks=[0, 3, 7, 11, 15], xticklabels=[f'{f[i]:.2f}' for i in [0,3,7,11,15]],
               xlabel='Frequency [cycles/day]')
        fig.colorbar(im, ax=ax, shrink=.8, pad=.02)
    counts = (coherence >= .8).sum(axis=1)
    hits = ', '.join(f'{name} ({n})' for name,n in zip(cf.FEATURES, counts) if n)
    finish(fig, out, 'cost_welch_screen',
           'Compare each feature with executed daily burn cost, including days with zero cost.',
           (f'Bins reaching the 0.8 screen: {hits}.' if hits else 'No feature reaches the 0.8 screen.') +
           ' Gray FRF bins fall below the screen. Phase and uncertainty share power with burn cost near '
           f'{f[np.argmax(normalized[0])]:.3f} cycles/day. Burn history shares the cadence of the same '
           'command sequence, and its forecast value is tested separately in the order comparison.')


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
def sensor_noise_acf(report, dt_hours, alpha, out):
    """Show each channel against its own pointwise reference band."""
    values = report['acf']
    pairs = report['acf_pairs']
    lags = np.arange(1, len(values)+1)
    bounds = np.divide(1.96, np.sqrt(pairs), out=np.full(pairs.shape, np.nan), where=pairs > 0)
    limit = 1.15*np.nanmax(np.abs(np.stack([values, bounds])), initial=.1)
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.4), sharex=True, sharey=True)
    for channel, (ax, curve, band) in enumerate(zip(axes.T.flat, values.T, bounds.T)):
        ax.fill_between(lags, -band, band, color='.91')
        ax.axhline(0, color='.45', lw=.7)
        ax.vlines(lags, 0, curve, color=BLUE, lw=1)
        ax.plot(lags, curve, '.', color=BLUE)
        ax.set(title=f"LSO {channel//2+1} {('α', 'δ')[channel%2]}",
               ylim=(-limit, limit), xticks=[1, 4, 8, 12])
    for ax in axes[:, 0]:
        ax.set_ylabel('ACF')
    axes[1, 1].set_xlabel(f'Lag [samples of {dt_hours:.2f} h]')
    n = report['eligible_whiteness_tests']
    rejected = np.count_nonzero(report['ljung_box_holm_p'] < alpha)
    result = (f'Holm-adjusted Ljung–Box rejects {rejected}/{n} eligible records at {alpha:.0%}. '
              if n else 'No sensor records are eligible for Ljung–Box. ')
    if n and not rejected:
        result += 'The recovered noise shows no detectable serial dependence at the tested lags.'
    finish(fig, out, 'sensor_noise_acf',
           'Check whether an angular measurement error predicts subsequent errors. '
           'Gray bands are nominal 95% pointwise references. Use the adjusted joint tests for the decision.',
           result)


@plt.rc_context(FIGURE_STYLE)
def budget_error_acf(forecast, horizon, out):
    """Check memory in held-out forecast errors using nonoverlapping targets."""
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    tests = []
    for record, q in enumerate(forecast, 1):
        error = (q['actual']-q['predicted'])[::horizon]
        lags = min(6, len(error)//5)
        if lags and np.ptp(error) > 0:
            cov = acov(error, lags)
            days = np.arange(1, lags+1)*horizon
            p = acorr_ljungbox(error, lags=[lags], return_df=True)['lb_pvalue'].iloc[0]
            tests.append((record, days, cov[1:]/cov[0], p))
    adjusted = holm([p for _, _, _, p in tests]) if tests else np.array([])
    colors = (BLUE, '#8b5200', '#008066')
    for (record, days, rho, _), p_value in zip(tests, adjusted):
        ax.plot(days, rho, '.-', color=colors[(record-1)%len(colors)],
                label=f'Year {record} · adjusted p = {p_value:.3g}')
    ax.axhline(0, color='.45', lw=.7)
    ax.set(title=f'Forecast-error ACF · disjoint {horizon}-day windows',
           xlabel='Lag [days]', ylabel='ACF')
    if tests:
        ax.set_xticks(np.unique(np.concatenate([days for _, days, _, _ in tests])))
        ax.legend(frameon=False, fontsize=8, loc='upper left')
    rejected = np.count_nonzero(adjusted < .05)
    result = f'Holm-adjusted Ljung–Box rejects zero autocorrelation at the tested lags in {rejected}/{len(tests)} eligible years at 5%.'
    if rejected:
        result += ' Forecast errors retain serial dependence.'
    finish(fig, out, 'budget_error_acf',
           f'Check whether a forecast error is related to earlier errors. At lag {2*horizon} days, '
           'compare errors separated by two budget windows.',
           result)


@plt.rc_context(FIGURE_STYLE)
def forecast_diagram(out):
    fig, ax = plt.subplots(figsize=(10.8, 3.4))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')

    def box(cx, cy, label, width, fill, edge):
        height = .16
        ax.add_patch(FancyBboxPatch((cx-width/2, cy-height/2), width, height,
                                    boxstyle='round,pad=.012,rounding_size=.018',
                                    facecolor=fill, edgecolor=edge, linewidth=1.1))
        ax.text(cx, cy, label, ha='center', va='center', fontsize=10)

    blue, green, gray = '#edf2ff', '#ecf5ec', '#f4f4f4'
    dark = '#353946'
    for x, y, text, width, fill, edge in (
        (.11,.68,'Nonlinear NRHO',.16,gray,dark),
        (.325,.68,'LSO measurements',.15,gray,dark),
        (.57,.68,'State estimate + covariance\nReference phase',.22,blue,BLUE),
        (.86,.68,'Next-window Δv forecast',.22,green,GREEN),
        (.57,.28,'Guidance planner',.19,blue,BLUE),
        (.86,.28,'One-year rolling budget\nDisjoint windows',.22,green,GREEN),
    ):
        box(x,y,text,width,fill,edge)
    for x0,y0,x1,y1 in ((.207,.68,.238,.68),(.414,.68,.445,.68),(.696,.68,.734,.68),
                         (.57,.585,.57,.375),(.86,.585,.86,.375)):
        ax.annotate('', xy=(x1,y1), xytext=(x0,y0),
                    arrowprops={'arrowstyle':'->','color':dark,'lw':1.25,'shrinkA':0,'shrinkB':0})
    ax.annotate('', xy=(.11,.585), xytext=(.459,.28),
                arrowprops={'arrowstyle':'->','color':BLUE,'lw':1.25,
                            'connectionstyle':'angle,angleA=180,angleB=90,rad=0',
                            'shrinkA':0,'shrinkB':0})
    ax.text(.28,.31,'Executed burn',ha='center',color=BLUE,fontsize=9)
    ax.annotate('Sensor noise', xy=(.325,.775), xytext=(.325,.92), ha='center', va='center',
                color=RED, fontsize=9, arrowprops={'arrowstyle':'->','color':RED,'lw':1.})
    finish(fig, out, 'rolling_forecast_block_diagram',
           'Trace the measurements through navigation into the forecast and the control loop.',
           'The forecast uses departure, covariance-derived uncertainty and phase. Forecasts estimate cost. The planner commands burns.')
