"""Matched simulation comparisons for the optical identification experiment."""
import matplotlib.pyplot as plt
import numpy as np

from .lso_course_plots import FIGURE_STYLE, angle_welch
from .lso_diagnostics import pooled_acf
from .lso_report_plots import BLUE, GREEN, RED, finish
from .lso_stationkeeping import measured_angle_offsets
from .measurements import ARCSEC, predict, wrap

LSO1_DECLINATION = 1


def _angle_difference(a, b):
    delta = a - b
    delta[..., 0] = wrap(delta[..., 0])
    return delta / ARCSEC


def matched_angle_records(orbit, record):
    """Evaluate noiseless and no-burn trajectories at the observed epochs."""
    times = np.arange(record.truth.shape[1])*orbit.dt
    nominal = np.array([orbit.observation_terms(k)[0] for k in range(len(times))])
    ideal = np.full_like(record.angles, np.nan)
    coast = np.full_like(ideal, np.nan)
    zero = np.zeros(3)
    for arc, truth in enumerate(record.truth):
        coast_state = orbit.state(truth[0], times[0])
        for k, t in enumerate(times):
            actual_state = orbit.state(truth[k], t)
            for site in np.flatnonzero(record.visible[arc, k]):
                sensor = orbit.sites[site]
                ideal[arc, k, site] = predict(t, actual_state, sensor)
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
    fig, (psd, coherence) = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True)
    for (label, q), color in zip(spectra.items(), (BLUE, GREEN, RED, '.55')):
        psd.semilogy(f, q['syy'][1:, 0]/86400, '.-', color=color, label=label)
    for label, q, color in (('Measured', measured, BLUE), ('Burn contribution', burn, GREEN)):
        coherence.plot(f, q['multiple_coherence'][1:, 0], '.-', color=color, label=label)
    coherence.axhline(threshold, color='.55', ls='--', lw=.8, label=f'{threshold:g} screen')
    coherence.set(ylabel='Multiple coherence', ylim=(0, 1.04))
    psd.set_ylabel('Welch PSD [arcsec²/(cycle/day)]')
    for ax in (psd, coherence):
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel('Frequency [cycles/day]')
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
