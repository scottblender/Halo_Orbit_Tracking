"""Compact course-style figures and decisions for rolling cost forecasts."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import cost_forecast as cf
from .lso_course_plots import FIGURE_STYLE
from .lso_diagnostics import pooled_acf
from .lso_report_plots import BLUE, GREEN, RED, finish
from .stationkeeping_diagnostics import holm, segment_stats, stationarity, welch_bundle


@plt.rc_context(FIGURE_STYLE)
def feature_moments(records, out):
    x = np.stack([r['x'] for r in records])
    time = records[0]['start']
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    fig, axes = plt.subplots(4, 3, figsize=(11, 8.8), sharex=True)
    rows = []
    order = (6, 7, 8, 9, *range(6), 10)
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
    axes.flat[-1].axis('off')
    axes.flat[0].legend(frameon=False, fontsize=8, loc='best')
    for ax in (axes[3, 0], axes[3, 1], axes[2, 2]):
        ax.tick_params(labelbottom=True)
    fig.supxlabel('Elapsed time [days]', fontsize=10)
    fig.suptitle('Forecast features over time across training runs')
    finish(fig, out, 'cost_feature_moments')
    return rows


@plt.rc_context(FIGURE_STYLE)
def feature_segment_moments(records, out):
    """Show the four segment estimates behind the mean and variance flags."""
    x = np.stack([r['x'] for r in records])
    order = (6, 7, 8, 9, *range(6), 10)
    stats = [[segment_stats(row[:, j]) for row in x] for j in order]
    segments = np.arange(1, 5)
    colors = plt.cm.viridis(np.linspace(.05, .75, len(records)))
    for moment, label in (('mu', 'Mean'), ('var', 'Variance')):
        fig, axes = plt.subplots(4, 3, figsize=(10.5, 8.1))
        for ax, j, feature_stats in zip(axes.flat, order, stats):
            ax.set_title(cf.FEATURES[j])
            ax.set(xticks=segments, xlim=(.75, 4.25))
            phase = j in (8, 9)
            if not phase:
                ax.axhspan(-1, 1, color='.9')
            for record, st, color in zip(records, feature_stats, colors):
                values = st[moment]
                if phase:
                    curve = values
                else:
                    band = 1.96*st[f'se_{moment}']
                    if band <= 0:
                        continue
                    curve = (values-values.mean())/band
                ax.plot(segments, curve, '.-', color=color, lw=.9,
                        label=str(int(record['seed'])))
                if not phase:
                    flagged = abs(curve) > 1
                    ax.scatter(segments[flagged], curve[flagged], s=28, facecolors='none',
                               edgecolors=RED, linewidths=.8, zorder=3)
            if phase:
                ax.set_ylabel('Raw · untested', fontsize=8)
            else:
                ax.axhline(0, color='.55', lw=.6)
        for ax in axes.flat[:8]:
            ax.tick_params(labelbottom=False)
        key = axes.flat[-1]
        key.axis('off')
        handles, labels = axes.flat[0].get_legend_handles_labels()
        key.legend(handles, labels, title='Training seed', frameon=False,
                   loc='center', fontsize=8, ncol=2)
        fig.suptitle(f'Forecast feature {label.lower()} across four training segments')
        fig.supxlabel('Consecutive segment', fontsize=10)
        finish(fig, out, f'cost_segment_{label.lower()}')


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
    fig.supxlabel('Lag [days]', fontsize=10)
    fig.suptitle('Autocorrelation of daily forecast features')
    finish(fig, out, 'cost_feature_acfs')
    return rho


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
    fig.suptitle('Frequency relationships between forecast features and daily burn cost')
    finish(fig, out, 'cost_welch_screen')


@plt.rc_context(FIGURE_STYLE)
def budget_ccfs(test, model, out):
    """Compare observed cost and signed forecast error on the same held-out windows."""
    observed = [(r['x'], r['actual']) for r in test]
    errors = [(r['x'], r['actual'] - r['predicted']) for r in test]
    cost, error = (cf.correlations(group) for group in (observed, errors))
    included = set(model['columns'])
    names = [name if j in included else f'{name} (candidate only)'
             for j, name in enumerate(cf.FEATURES)]
    fig, axes = plt.subplots(4, 3, figsize=(11, 8.3), sharex=True, sharey=True)
    lags = np.arange(cost.shape[1])
    rows = []
    for ax, name, c, e in zip(axes.flat, names, cost, error):
        ax.axhline(0, color='.62', lw=.7)
        for offset, values, color, marker, label in (
            (-.15, c, BLUE, 'o', 'Observed burn total'),
            (.15, e, RED, 's', 'Forecast error (actual − predicted)'),
        ):
            ax.vlines(lags+offset, 0, values, color=color, lw=.8)
            ax.plot(lags+offset, values, marker, ms=3, color=color, label=label)
        ax.set(title=name, xticks=[0, 5, 10, 15], ylim=(-1, 1))
        if np.isfinite(c).any() and np.isfinite(e).any():
            cost_lead = int(np.nanargmax(abs(c)))
            error_lead = int(np.nanargmax(abs(e)))
            rows.append((name, cost_lead, c[cost_lead], error_lead, e[error_lead]))
    axes.flat[-1].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle('Feature correlations with actual burn totals and forecast errors')
    fig.legend(handles, labels, frameon=False, loc='upper center',
               bbox_to_anchor=(.5, .96), ncol=2)
    for ax in axes[:, 0]:
        ax.set_ylabel('Correlation')
    axes[2, 2].tick_params(labelbottom=True)
    fig.supxlabel('Days from feature measurement to forecast start', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .91), pad=1.4)
    finish(fig, out, 'cost_input_residual_ccf', apply_layout=False)
    return rows


@plt.rc_context(FIGURE_STYLE)
def forecast_validation(test, last_origin, horizon, out):
    actual, prediction, outside = (
        np.concatenate([r[key][r['start'] <= last_origin] for r in test])
        for key in ('actual', 'predicted', 'outside')
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    lim = 1.03*max(actual.max(), prediction.max())
    ax.plot([0,lim], [0,lim], color='.55', lw=.9, label='Equal cost')
    for bad, color, label in ((False, BLUE, 'Inside corridor'), (True, RED, 'Corridor violation')):
        use = outside == bad
        if use.any():
            ax.scatter(actual[use], prediction[use], s=12, alpha=.52, color=color, label=label)
    ax.set(title=f'Predicted versus actual {horizon}-day burn totals',
           xlabel=f'Actual {horizon}-day burn total [m/s]',
           ylabel=f'Predicted {horizon}-day burn total [m/s]',
           xlim=(0,lim), ylim=(0,lim), aspect='equal')
    ax.legend(frameon=False, fontsize=8)
    finish(fig, out, 'heldout_window_cost')


@plt.rc_context(FIGURE_STYLE)
def annual_cost(years, test, limits, out, *, uncontrolled):
    """Compare the held-out daily peak departures with the no-burn baseline."""
    fig, (position, velocity, cost) = plt.subplots(3, 1, figsize=(9, 7.4), sharex=True)
    seeds = {int(record['seed']): record for record in test}
    records = [seeds[y['seed']] for y in years]
    edges = records[0]['corridor_edges']
    days = years[0]['days']
    if any(not np.array_equal(r['corridor_edges'], edges) for r in records):
        raise ValueError('Held-out corridor time bins must agree')
    if any(not np.array_equal(y['days'], days) for y in years):
        raise ValueError('Held-out forecast windows must agree')
    daily = np.stack([r['corridor_peaks'] for r in records])
    peak_values = daily.max(axis=1)
    baseline_days, baseline_state, _ = uncontrolled
    use = baseline_days <= days[-1]
    baseline_days, baseline_state = baseline_days[use], baseline_state[use]
    baseline_edges, baseline = cf.daily_corridor_peaks(
        baseline_days, np.linalg.norm(baseline_state[:, :3], axis=1),
        np.linalg.norm(baseline_state[:, 3:], axis=1), baseline_days[-1])
    for j, ax in enumerate((position, velocity)):
        data = daily[:, :, j]
        low, high = data.min(axis=0), data.max(axis=0)
        ax.fill_between(edges, np.r_[low, low[-1]], np.r_[high, high[-1]],
                        step='post', color=BLUE, alpha=.19, label='Range across guided runs')
        ax.stairs(data.mean(axis=0), edges, baseline=None, color=BLUE,
                  lw=1., label=f'Mean of {len(years)} guided runs')
        ax.stairs(baseline[:, j], baseline_edges, baseline=None, color='.25',
                  lw=1.15, label='No-burn example')
        for year in years:
            if year['first_exit'] is not None:
                ax.axvline(year['first_exit'], color=RED, lw=.7, ls=':')
    for ax, limit, label, unit in zip((position, velocity), limits,
                                    ('Peak position deviation', 'Peak velocity deviation'), ('km', 'm/s')):
        ax.axhline(limit, color=RED, lw=1., ls='--', label='Departure limit')
        ax.set_yscale('symlog', linthresh=limit, linscale=2)
        ax.set(ylabel=f'{label} [{unit}]', ylim=(0, max(1.12*limit, ax.get_ylim()[1])))
    position.legend(frameon=False, fontsize=8, ncol=2, loc='lower left',
                    bbox_to_anchor=(0, 1.01))
    position.set_title('Guided departures versus an uncontrolled trajectory', pad=35)
    cost.plot(days, np.mean([y['actual'] for y in years], axis=0),
              color=BLUE, label='Mean actual burn total')
    cost.plot(days, np.mean([y['predicted'] for y in years], axis=0),
              color=GREEN, ls='--', label='Mean forecast total')
    cost.set(xlabel='Elapsed time [day]', ylabel='Cumulative burn total [m/s]',
             xlim=(0, days[-1]))
    cost.legend(frameon=False, fontsize=8, loc='upper left')
    finish(fig, out, 'annual_rolling_cost')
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
    fig.suptitle('Autocorrelation of injected telescope angle errors')
    finish(fig, out, 'sensor_noise_acf')
    return rejected, n


def budget_error_whiteness(forecast, horizon):
    """Test held-out forecast errors from nonoverlapping targets."""
    p_values = []
    for record in forecast:
        error = (record['actual']-record['predicted'])[::horizon]
        lags = min(6, len(error)//5)
        if lags and np.ptp(error) > 0:
            result = acorr_ljungbox(error, lags=[lags], return_df=True)
            p_values.append(result['lb_pvalue'].iloc[0])
    adjusted = holm(p_values) if p_values else np.array([])
    return np.count_nonzero(adjusted < .05), len(p_values)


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
    fig.suptitle('From telescope angles to a rolling station-keeping budget')
    finish(fig, out, 'rolling_forecast_block_diagram')
