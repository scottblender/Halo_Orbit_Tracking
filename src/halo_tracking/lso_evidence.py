"""Matched simulation comparisons for the optical identification experiment."""
import matplotlib.pyplot as plt
import numpy as np

from .lso_course_plots import FIGURE_STYLE, angle_welch
from .lso_diagnostics import correlation_bounds, pooled_acf
from .lso_report_plots import BLUE, GREEN, RED, finish
from .lso_stationkeeping import measured_angle_offsets
from .measurements import ARCSEC, predict, wrap
from scipy.stats import norm

LSO1_DECLINATION = 1


@plt.rc_context(FIGURE_STYLE)
def open_loop_diagram(orbit, out):
    """Lecture 2 signal paths for the identification experiment."""
    fig, ax = plt.subplots(figsize=(9.2, 2.3))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    boxes = [(.115, 'Commanded burn\n$u_k$'), (.35, 'Actuator gains +\nnonlinear orbit'),
             (.60, 'LSO sightline\ngeometry'), (.875, 'Visibility mask +\nmeasured angles')]
    for x, label in boxes:
        ax.text(x, .38, label, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.4', fc='#edf1ff', ec=BLUE))
    for left, right in ((.19, .26), (.44, .52), (.69, .74), (.77, .79)):
        ax.annotate('', xy=(right, .38), xytext=(left, .38), arrowprops={'arrowstyle': '->'})
    ax.text(.755, .38, '+', ha='center', va='center')
    ax.annotate('Additive sensor noise', xy=(.755, .49), xytext=(.755, .83),
                ha='center', va='center', color=RED,
                arrowprops={'arrowstyle': '->', 'color': RED})
    finish(fig, out, 'open_loop_identification_paths',
           'Trace the input, system, disturbance and output of the open-loop identification experiment.',
           f'Physics supplies the orbit and geometry. The fit estimates burn gains from visible angles. '
           f'The simulator adds independent noise with {orbit.sigma_angle/ARCSEC:g} arcsec SD after evaluating the sightline.')


def _angle_difference(a, b):
    delta = a - b
    delta[..., 0] = wrap(delta[..., 0])
    return delta / ARCSEC


def ideal_angles_at_truth(orbit, record):
    """Noiseless measurements with the original observation mask."""
    ideal = np.full_like(record.angles, np.nan)
    for arc, truth in enumerate(record.truth):
        for k, departure in enumerate(truth):
            t = k*orbit.dt
            state = orbit.state(departure, t)
            for site in np.flatnonzero(record.visible[arc, k]):
                ideal[arc, k, site] = predict(t, state, orbit.sites[site])
    return ideal


def matched_angle_records(orbit, record):
    """Evaluate noiseless and no-burn trajectories at the observed epochs."""
    times = np.arange(record.truth.shape[1])*orbit.dt
    nominal = np.array([orbit.observation_terms(k)[0] for k in range(len(times))])
    ideal = ideal_angles_at_truth(orbit, record)
    coast = np.full_like(ideal, np.nan)
    zero = np.zeros(3)
    for arc, truth in enumerate(record.truth):
        coast_state = orbit.state(truth[0], times[0])
        for k, t in enumerate(times):
            for site in np.flatnonzero(record.visible[arc, k]):
                sensor = orbit.sites[site]
                coast[arc, k, site] = predict(t, coast_state, sensor)
            if k < len(times)-1:
                coast_state, _, _ = orbit.step(coast_state, k, zero)
    return {
        'Measured': measured_angle_offsets(orbit, record),
        'Burn contribution': _angle_difference(ideal, coast).reshape(*ideal.shape[:2], -1),
        'Initial departure': _angle_difference(coast, nominal).reshape(*ideal.shape[:2], -1),
        'Sensor noise': _angle_difference(record.angles, ideal).reshape(*ideal.shape[:2], -1),
    }


@plt.rc_context(FIGURE_STYLE)
def measurement_moments(orbit, offsets, split, out):
    """Show the time record and its ensemble moments on the same date axis."""
    y = offsets[..., LSO1_DECLINATION]
    days = np.arange(y.shape[1])*orbit.dt_s/86400
    n = np.isfinite(y).sum(axis=0)
    mean = np.full(len(days), np.nan)
    std = mean.copy()
    mean[n > 0] = np.nanmean(y[:, n > 0], axis=0)
    std[n > 1] = np.nanstd(y[:, n > 1], axis=0, ddof=1)
    fig, (ax, spread) = plt.subplots(2, 1, figsize=(8.6, 4.7), sharex=True)
    ax.plot(days, y.T, color='.73', lw=.7)
    ax.plot(days, mean, color=BLUE, label='Ensemble mean')
    ax.fill_between(days, mean-std, mean+std, color=BLUE, alpha=.15, label='Mean ± 1 SD')
    ax.axhline(0, color='.6', lw=.8)
    ax.legend(frameon=False, fontsize=9)
    ax.set(title=f'LSO 1 declination offsets · {split}', ylabel='Offset [arcsec]')
    spread.plot(days, std, color=BLUE)
    spread.set(ylabel='Ensemble SD [arcsec]', xlabel='Elapsed time [day]')
    finish(fig, out, f'{split}_lso1_moments',
           'Compare the individual measured angle-offset records with their pointwise mean and spread.',
           'The band shows across-trajectory spread at each visible epoch. Changing spread and level are evidence of nonstationary behavior in this measurement.')


@plt.rc_context(FIGURE_STYLE)
def matched_impulses(orbit, out):
    """Replay the same burn near the sampled minimum and maximum lunar range."""
    nominal = orbit.reference(np.arange(orbit.n)*orbit.dt)
    moon = np.array([1-orbit.cfg['mu'], 0., 0.])
    radius = np.linalg.norm(nominal[:3].T-moon, axis=1)*orbit.cfg['length_unit_km']
    phases = (int(radius.argmin()), int(radius.argmax()))
    n = orbit.settings['horizon_steps']
    time = np.arange(n+1)*orbit.dt_s/3600
    command = np.array([1e-3, 0., 0.])
    zero = np.zeros(3)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
    ends = []
    for ax, k, label in zip(axes, phases, ('Near minimum lunar range', 'Near maximum lunar range')):
        burn = coast = np.asarray(orbit.reference(k*orbit.dt))
        local = np.zeros(6)
        exact_x = [0.]
        stm_x = [0.]
        for delay in range(n):
            step = k+delay
            impulse = command if delay == 0 else zero
            burn, _, _ = orbit.step(burn, step, impulse)
            coast, _, _ = orbit.step(coast, step, zero)
            exact_x.append(1000*(orbit.S @ (burn-coast))[0])
            phase = step % orbit.n
            local = orbit.A[phase] @ local + orbit.B[phase] @ impulse
            stm_x.append(1000*orbit.scale[0]*local[0])
        ax.plot(time, exact_x, color=GREEN, lw=1.7, label='Nonlinear burn minus coast')
        ax.plot(time, stm_x, color=BLUE, ls='--', label='Phase-indexed STM')
        ax.axhline(0, color='.65', lw=.8)
        ax.set(title=f'{label}\n{360*k/orbit.n:.1f}° phase · {radius[k]:,.0f} km',
               xlabel='Hours since burn')
        ends.append(exact_x[-1])
        ax.scatter(time[-1], exact_x[-1], color=GREEN, s=14, zorder=3)
        ax.annotate(f'{exact_x[-1]:.1f} m', (time[-1], exact_x[-1]),
                    xytext=(-5, -12), textcoords='offset points',
                    ha='right', va='top', color=GREEN)
    axes[0].set_ylabel('Burn-induced x displacement [m]')
    axes[0].legend(frameon=False, fontsize=8)
    finish(fig, out, 'matched_impulses',
           'Compare the same +x, 1 mm/s impulse at two phases, starting on the nominal orbit in each case. Subtract a matched no-burn trajectory to isolate the impulse response.',
           f'After {time[-1]:.1f} h, the x displacements are {ends[0]:.1f} m and {ends[1]:.1f} m. '
           'The local response depends on when in the orbit the burn occurs.')


@plt.rc_context(FIGURE_STYLE)
def sensor_noise_acf(records, sigma, lags, out):
    """Compare the ACF of the measured offset with the known noise injection."""
    noise = records['Sensor noise']
    c = LSO1_DECLINATION
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharex=True, sharey=True)
    lag = np.arange(1, lags+1)
    lag_one = []
    for ax, label, color in zip(axes, ('Measured', 'Sensor noise'), (BLUE, GREEN)):
        acf, count = pooled_acf(records[label], lags)
        lag_one.append(acf[0, c])
        ax.vlines(lag, 0, acf[:, c], color=color)
        ax.plot(lag, acf[:, c], '.', color=color)
        ax.axhline(0, color='.5', lw=.8)
        ax.set(xlabel='Lag [samples]', title=f'LSO 1 declination · {label.lower()}')
        if label == 'Sensor noise':
            band = np.divide(1.96, np.sqrt(count[:, c]), out=np.full(lags, np.nan),
                             where=count[:, c] > 0)
            ax.fill_between(lag, -band, band, color='.9', zorder=0)
        ax.text(.96, .90, f'Lag 1 = {lag_one[-1]:.2f}', transform=ax.transAxes,
                ha='right', va='top', color=color)
    axes[0].set_ylabel('Autocorrelation')
    observed = np.nanstd(noise[..., c], ddof=1)
    finish(fig, out, 'sensor_noise_acf',
           'Subtract the ideal sightline at the simulated spacecraft state to recover the injected sensor noise. Gray bands are approximate pointwise white-noise bounds.',
           f'Lag-one autocorrelation is {lag_one[0]:.2f} for the measured offset and {lag_one[1]:.2f} '
           f'for the isolated noise. Its sample SD is {observed:.2f} arcsec versus {sigma:g} arcsec injected. '
           'The simulator defines the injection point.')


@plt.rc_context(FIGURE_STYLE)
def burn_explanation(orbit, commands, records, length, threshold, out):
    """Use identical observed windows to compare coherence with and without nuisance terms."""
    c = LSO1_DECLINATION
    spectra = {label: angle_welch(commands, values[..., c:c+1], 1/orbit.dt_s, length)[0]
               for label, values in records.items()}
    measured, burn = (spectra[label] for label in ('Measured', 'Burn contribution'))
    if measured is None or burn is None:
        return
    assert all(q['segments'] == measured['segments'] for q in spectra.values())
    f = measured['f'][1:]*86400
    fig, (psd, coherence) = plt.subplots(2, 1, figsize=(8.4, 5.3), sharex=True)
    for (label, q), color in zip(spectra.items(), (BLUE, GREEN, RED, '.55')):
        psd.semilogy(f, q['syy'][1:, 0]/86400, '.-', color=color, label=label)
    for label, q, color in (('Measured', measured, BLUE), ('Burn contribution', burn, GREEN)):
        coherence.plot(f, q['multiple_coherence'][1:, 0], '.-', color=color, label=label)
    coherence.axhline(threshold, color='.55', ls='--', lw=.8, label=f'{threshold:g} screen')
    coherence.set(ylabel='Multiple coherence', ylim=(0, 1.04))
    psd.set_ylabel('Welch PSD [arcsec²/(cycle/day)]')
    for ax in (psd, coherence):
        ax.axvline(f[0], color='.6', ls=':', lw=.9)
        ax.legend(frameon=False, fontsize=8)
    coherence.set_xlabel('Frequency [cycles/day]')
    fig.suptitle(f'LSO 1 declination · {length}-sample Hann windows · {measured["segments"]} averages')
    peak_measured = np.nanmax(measured['multiple_coherence'][1:, 0])
    peak_burn = np.nanmax(burn['multiple_coherence'][1:, 0])
    first_bin = [q['syy'][1, 0]/86400 for q in spectra.values()]
    finish(fig, out, 'what_the_burns_explain',
           'Compare measured angles with the isolated burn response from matched trajectories. The PSDs of the initial-departure and sensor terms show their scales on the same visible windows.',
           f'At {f[0]:.2f} cycles/day, the burn contribution has PSD {first_bin[1]:.3g}, versus '
           f'{first_bin[2]:.3g} for the initial departure and {first_bin[3]:.3g} for sensor noise '
           'in arcsec²/(cycle/day). Peak multiple coherence is '
           f'{peak_measured:.2f} for measured angles and {peak_burn:.2f} for the isolated burn contribution. '
           'The component PSDs need not add because they can have nonzero cross-spectra.')


@plt.rc_context(FIGURE_STYLE)
def noise_likelihood_check(orbit, record, standardized, lags, out):
    """Check the Gaussian working model and the lag structure on held-out data."""
    site = LSO1_DECLINATION//2
    delta = (record.angles[..., site, 1] - ideal_angles_at_truth(orbit, record)[..., site, 1])
    noise = delta/orbit.sigma_angle
    innovation = standardized[..., LSO1_DECLINATION]
    series = (noise, innovation)
    extent = np.ceil(max(np.nanmax(abs(x)) for x in series))
    bins = np.linspace(-extent, extent, 25)
    x = np.linspace(-extent, extent, 301)
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex='row', sharey='row')
    for (hist, corr), sample, title, color in zip(
            axes.T, series, ('Recovered sensor noise', 'Global-model innovation'), (GREEN, BLUE)):
        observed = sample[np.isfinite(sample)]
        hist.hist(observed, bins=bins, density=True, color=color, alpha=.30)
        hist.plot(x, norm.pdf(x), color='.35', lw=1.2, label='Standard normal')
        hist.axvline(0, color='.6', lw=.7)
        hist.set(title=title, xlabel='Standardized value')
        hist.text(.96, .93, f'Mean {observed.mean():.2f}\nSD {observed.std(ddof=1):.2f}',
                  transform=hist.transAxes, ha='right', va='top')
        acf, count = pooled_acf(sample[..., None], lags)
        lag = np.arange(1, lags+1)
        band = np.divide(1.96, np.sqrt(count[:, 0]), out=np.full(lags, np.nan),
                         where=count[:, 0] > 0)
        corr.fill_between(lag, -band, band, color='.9')
        corr.vlines(lag, 0, acf[:, 0], color=color)
        corr.plot(lag, acf[:, 0], '.', color=color)
        corr.axhline(0, color='.6', lw=.8)
        corr.set_xlabel('Lag [samples]')
    axes[0, 0].set_ylabel('Density')
    axes[1, 0].set_ylabel('ACF')
    axes[0, 0].legend(frameon=False, fontsize=8, loc='upper left')
    finish(fig, out, 'heldout_noise_likelihood',
           'Use identical histogram bins and a standard normal reference. The bottom panels check serial dependence separately.',
           'The left panel uses the known LSO 1 declination noise divided by the injected standard deviation. The right panel uses the corresponding Cholesky-standardized predictor coordinate, which can mix visible angle residuals. A spread different from one indicates a covariance calibration discrepancy in this sample.')


@plt.rc_context(FIGURE_STYLE)
def gain_sensitivities(global_fit, periodic_fit, out):
    """Display singular values of the data-only standardized innovation Jacobian."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax, fit, title, color in zip(axes, (global_fit, periodic_fit),
                                     ('Global gains', 'Periodic gain knots'), (BLUE, GREEN)):
        values = fit['jacobian_singular_values']
        ax.semilogy(np.arange(1, len(values)+1), values, 'o-', ms=4, color=color)
        ratio = values[0]/values[-1] if values[-1] else np.inf
        ax.set(title=f'{title} · condition ratio {ratio:.2g}', xlabel='Singular direction')
    axes[0].set_ylabel('Innovation sensitivity')
    finish(fig, out, 'gain_sensitivities',
           'Compare the directions constrained by the training innovations in each gain parameterization.',
           'Smaller singular values indicate gain combinations that change the residuals less. The periodic sensitivity uses the data matrix before adding the smoothing penalty.')


@plt.rc_context(FIGURE_STYLE)
def residual_by_telescope(report, alpha, out):
    """Show both angle channels per telescope using the global screening limits."""
    lags = report['lags']
    lag = np.arange(1, lags+1)
    delay = np.arange(1, lags+2)
    acf_bounds, ccf_bounds = correlation_bounds(report, alpha)
    level = f'{100*(1-alpha):g}%'
    acf_crossings = abs(report['acf']) > acf_bounds
    ccf_crossings = abs(report['ccf']) > ccf_bounds
    adjusted = report['ljung_box_holm_p']
    limit = 1.08*max(np.nanmax(abs(values), initial=.1)
                     for values in (report['acf'], report['ccf'], acf_bounds, ccf_bounds))
    rows = []
    for site in range(report['acf'].shape[1] // 2):
        telescope = site + 1
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.6), sharex='col', sharey=True)
        fig.suptitle(f'Lunar telescope {telescope} · One-step angle prediction errors')
        for angle, (left, right) in enumerate(axes):
            channel = 2*site + angle
            name = ('Right ascension', 'Declination')[angle]
            acf = report['acf'][:, channel]
            band = acf_bounds[:, channel]
            left.fill_between(lag, -band, band, color='.9', label=f'{level} pointwise band')
            left.vlines(lag, 0, acf, color=BLUE)
            left.plot(lag, acf, 'o', color=BLUE, ms=3)
            outside = acf_crossings[:, channel]
            left.scatter(lag[outside], acf[outside], s=36, facecolors='none',
                         edgecolors=RED, zorder=4)

            # The three burn axes share the same observed pairs in this experiment.
            band = ccf_bounds[:, channel, 0]
            right.fill_between(delay, -band, band, color='.9',
                               label=f'{level} simultaneous limit')
            for j, (axis, color, marker) in enumerate(zip('xyz', (BLUE, GREEN, RED), 'os^')):
                x = delay + .16*(j-1)
                values = report['ccf'][:, channel, j]
                right.vlines(x, 0, values, color=color)
                right.plot(x, values, marker, color=color, ms=3, label=f'{axis} burn')
                outside = ccf_crossings[:, channel, j]
                right.scatter(x[outside], values[outside], s=36, facecolors='none',
                              edgecolors=RED, zorder=4)
            for ax in (left, right):
                ax.axhline(0, color='.6', lw=.8)
            left.set_ylabel(f'{name}\nCorrelation')
        axes[0, 0].set_title('H · Error vs. earlier error')
        axes[0, 1].set_title('G · Error vs. earlier burn command')
        axes[0, 0].set_ylim(-limit, limit)
        axes[1, 0].set_xlabel('Time between angle errors [samples]')
        axes[1, 1].set_xlabel('Time from burn to angle error [samples]')
        acf_handles, acf_labels = axes[0, 0].get_legend_handles_labels()
        ccf_handles, ccf_labels = axes[0, 1].get_legend_handles_labels()
        fig.legend(acf_handles + ccf_handles, acf_labels + ccf_labels,
                   loc='upper center', bbox_to_anchor=(.5, .92),
                   frameon=False, ncol=5, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, .88))
        finish(fig, out, f'heldout_residual_telescope_{telescope}', apply_layout=False)

        channels = slice(2*site, 2*telescope)
        rows.append((telescope, np.count_nonzero(ccf_crossings[:, channels]),
                     np.count_nonzero(acf_crossings[:, channels]),
                     np.count_nonzero(adjusted[:, channels] < alpha),
                     np.count_nonzero(np.isfinite(adjusted[:, channels]))))
    return rows
