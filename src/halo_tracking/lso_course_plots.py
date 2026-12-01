"""Studio-style plots for the visibility-limited system identification study."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from .lso_diagnostics import correlation_bounds
from .lso_report_plots import BLUE, GREEN, RED, finish
from .stationkeeping_diagnostics import segment_stats, welch_bundle


ANGLE_NAMES = ('Right ascension', 'Declination')
COLORS = (BLUE, GREEN, RED)
FIGURE_STYLE = {'font.size': 11, 'figure.dpi': 110, 'font.weight': 'normal',
                'axes.labelsize': 10, 'axes.titlesize': 11, 'axes.titleweight': 'normal',
                'axes.labelweight': 'normal', 'axes.spines.top': False,
                'axes.spines.right': False, 'lines.linewidth': 1.05,
                'xtick.labelsize': 9, 'ytick.labelsize': 9}


def visible_runs(angles):
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(angles), False]))
    return list(zip(edges[::2], edges[1::2]))


def longest_bounds(angles):
    return max(visible_runs(angles), key=lambda bounds: bounds[1]-bounds[0], default=(0, 0))


@plt.rc_context(FIGURE_STYLE)
def raw_angle_overview(orbit, experiment, out):
    """Show angle moments, visibility coverage and low-variance detail."""
    angles = experiment.angles
    day = np.arange(angles.shape[1])*orbit.dt_s/86400
    boundaries = day[orbit.n:-1:orbit.n]
    count = np.isfinite(angles).sum(axis=0)
    means = np.full(count.shape, np.nan)
    ra = angles[..., 0]
    means[..., 0] = np.where(
        count[..., 0] > 0, np.arctan2(np.nansum(np.sin(ra), axis=0),
                                     np.nansum(np.cos(ra), axis=0)), np.nan)
    np.divide(np.nansum(angles[..., 1], axis=0), count[..., 1],
              out=means[..., 1], where=count[..., 1] > 0)
    deviations = angles - means
    deviations[..., 0] = (deviations[..., 0] + np.pi) % (2*np.pi) - np.pi
    variance = np.divide(np.nansum(np.rad2deg(deviations)**2, axis=0)*3600**2,
                         count-1, out=np.full(means.shape, np.nan), where=count > 1)

    mean_deg = np.rad2deg(means)
    visible = experiment.visible.sum(axis=0)
    figures = (
        (False,
         f'Telescope angle means, variances, and visibility across {len(angles)} runs', 'raw_telescope_angle_moments'),
        (True, 'First-orbit variance in telescope right ascension and declination', 'raw_telescope_variance_detail'),
    )
    for zoom, title, filename in figures:
        nrows = 2 if zoom else 5
        fig, axes = plt.subplots(nrows, angles.shape[2], figsize=(10.5, 2*nrows),
                                sharex=True, squeeze=False)
        variance_axes = axes if zoom else axes[2:4]
        window = slice(orbit.n + 1) if zoom else slice(None)
        variance_day = day[window]
        for angle, name in enumerate(ANGLE_NAMES):
            color = COLORS[angle]
            if not zoom:
                for site, ax in enumerate(axes[angle]):
                    ax.plot(day, mean_deg[:, site, angle], '.', color=color, ms=3)
                axes[angle, 0].set_ylabel(f'{name}\nMean [deg]')
            for site, ax in enumerate(variance_axes[angle]):
                values = variance[window, site, angle]
                observed = np.isfinite(values)
                if zoom and observed.any():
                    # Limit each panel independently so spikes do not hide small changes.
                    cap = max(np.quantile(values[observed], .75), np.finfo(float).eps)
                    above = values > cap
                    ax.plot(variance_day[~above], values[~above], '.', color=color, ms=3)
                    ax.plot(variance_day[above], np.full(above.sum(), cap), '^', color='.5', ms=3)
                    ax.set_ylim(0, 1.08*cap)
                else:
                    ax.plot(variance_day, values, '.', color=color, ms=3)
            variance_axes[angle, 0].set_ylabel(f'{name}\nVariance [arcsec²]')
        if not zoom:
            for site, ax in enumerate(axes[-1]):
                ax.step(day, visible[:, site], where='mid', color='.25')
                ax.set(ylim=(-.3, len(angles)+.3), yticks=[0, len(angles)//2, len(angles)])
            axes[-1, 0].set_ylabel('NRHO visibility gate\nVisible runs')
            for ax in axes.flat:
                for boundary in boundaries:
                    ax.axvline(boundary, color='.68', ls='--', lw=.8, zorder=0)
        for site, ax in enumerate(axes[0], start=1):
            ax.set_title(f'Lunar telescope {site}')
        for ax in axes[-1]:
            ax.set_xlabel('Elapsed time [days]')
        axes[0, 0].set_xlim(0, variance_day[-1])
        fig.suptitle(title)
        finish(fig, out, filename)


@plt.rc_context(FIGURE_STYLE)
def ensemble_moments(orbit, offsets, split, out):
    day = np.arange(offsets.shape[1])*orbit.dt_s/86400
    fig, axes = plt.subplots(4, 3, figsize=(12, 9), sharex=True)
    for site, column in enumerate(axes.T):
        angles = offsets[..., 2*site:2*site+2]
        counts = np.isfinite(angles).sum(axis=0)
        means = np.divide(np.nansum(angles, axis=0), counts,
                          out=np.full(counts.shape, np.nan), where=counts > 0)
        variance = np.divide(np.nansum((angles-means)**2, axis=0), counts-1,
                             out=np.full(counts.shape, np.nan), where=counts > 1)
        paired = np.isfinite(angles).all(axis=-1)
        count = paired.sum(axis=0)
        pair_mean = np.divide(np.where(paired[..., None], angles, 0).sum(axis=0),
                              count[:, None], out=np.full(counts.shape, np.nan),
                              where=count[:, None] > 0)
        product = np.prod(angles-pair_mean, axis=-1)
        covariance = np.divide(np.where(paired, product, 0).sum(axis=0), count-1,
                               out=np.full(len(day), np.nan), where=count > 1)
        for c, name in enumerate(ANGLE_NAMES):
            column[0].plot(day, means[:, c], color=COLORS[c], label=name)
            column[1].plot(day, np.sqrt(variance[:, c]), color=COLORS[c])
        column[2].plot(day, covariance, color=BLUE)
        column[2].axhline(0, color='grey', lw=.7)
        column[3].step(day, count, where='mid', color='grey')
        column[3].set(xlabel='Elapsed time [day]', ylim=(-.2, len(offsets)+.2))
        column[0].set_title(f'LSO {site+1}')
    axes[0, 0].legend(fontsize=8)
    for ax, label in zip(axes[:, 0], ('Mean μ[t] [arcsec]', 'Std. dev. σ[t] [arcsec]',
                                       'Cov(α, δ) [arcsec²]', 'Visible trajectories')):
        ax.set_ylabel(label)
    fig.suptitle('Across trajectories at each orbital epoch', fontsize=12)
    finish(fig, out, f'{split}_angle_moments',
           f'Estimate moments at each orbit epoch across {len(offsets)} independent {split} trajectories.',
           'The traces show the mean, scatter and paired-angle covariance changing over visible phases. Standard deviation and covariance require at least two visible trajectories.')


@plt.rc_context(FIGURE_STYLE)
def sky_plane_comparison(orbit, offsets, split, out):
    """Compare coordinate scatter with first-order sky-plane scatter for LSO 2."""
    angles = offsets[..., 2:4]
    counts = np.isfinite(angles).sum(axis=0)
    eligible = np.all(counts > 1, axis=-1)
    if not eligible.any():
        return
    t = np.arange(len(eligible))
    nominal_delta = np.array([orbit.observation_terms(k)[0][1, 1] for k in t])
    day = t*orbit.dt_s/86400
    std = np.full((len(t), 2), np.nan)
    std[eligible] = np.nanstd(angles[:, eligible], axis=0, ddof=1)
    tangential = std[:, 0]*np.cos(nominal_delta)
    peak = int(np.nanargmax(std[:, 0]))
    fig, (raw, sky) = plt.subplots(2, 1, figsize=(8.5, 4.7), sharex=True)
    raw.plot(day, std[:, 0], color=BLUE, label=r'Raw right ascension $\sigma_\alpha$')
    sky.plot(day, tangential, color=BLUE, label=r'$\sigma_\alpha\cos\delta_{\mathrm{ref}}$')
    sky.plot(day, std[:, 1], color=GREEN, ls='--', label=r'$\sigma_\delta$')
    for ax in (raw, sky):
        ax.axvline(day[peak], color='grey', ls=':', lw=.9)
        ax.set_ylabel('Spread [arcsec]')
        ax.legend(loc='upper left', fontsize=9, frameon=False)
    sky.set_xlabel('Elapsed time [day]')
    raw.set_title(f'LSO 2 · {split} trajectories · day {day[peak]:.2f} marked')
    finish(fig, out, f'{split}_sky_plane_comparison',
           'Right ascension stretches near the celestial pole. Multiplying its local spread by the cosine of nominal declination gives the first-order east–west sky-plane spread.',
           f'At the peak, nominal declination is {np.degrees(nominal_delta[peak]):.1f}°. '
           f'Right-ascension spread changes from {std[peak, 0]:,.0f} to {tangential[peak]:.0f} arcsec '
           f'in the sky-plane approximation. Declination spread is {std[peak, 1]:.0f} arcsec.')


@plt.rc_context(FIGURE_STYLE)
def stationarity_example(orbit, offsets, rows, seeds, split, out):
    """Apply the Studio 6 layout to one named angle before the full comparison."""
    arc = rows[1]['arc']
    start, stop = longest_bounds(offsets[arc, :, 1])
    if rows[1]['adf_p'] is None:
        return
    series = offsets[arc, start:stop, 1]
    st = segment_stats(series)
    day = (start+np.arange(len(series)))*orbit.dt_s/86400
    length = st['L']
    colors = plt.cm.viridis(np.linspace(.08, .87, 4))
    fig = plt.figure(figsize=(9, 6))
    grid = fig.add_gridspec(3, 2)
    trace = fig.add_subplot(grid[0, :])
    trace.plot(day, series, color='.7')
    centres = []
    for i, color in enumerate(colors):
        section = slice(i*length, (i+1)*length)
        trace.plot(day[section], series[section], color=color, label=f'{i+1}')
        centres.append(day[section].mean())
    trace.set(title=f'LSO 1 declination · {split} seed {seeds[arc]}',
              xlabel='Elapsed time [day]', ylabel='Offset [arcsec]')
    trace.legend(title='Segment', ncol=4, fontsize=8, frameon=False)
    for col, (key, se, label) in enumerate((('mu', 'se_mu', 'Mean [arcsec]'),
                                           ('var', 'se_var', 'Variance [arcsec²]'))):
        ax = fig.add_subplot(grid[1, col])
        values = st[key]
        level, band = values.mean(), 1.96*st[se]
        ax.axhspan(level-band, level+band, color='#E6E6E6')
        ax.axhline(level, color='#8C8C8C', lw=.8)
        ax.plot(centres, values, color='#8C8C8C')
        ax.scatter(centres, values, color=colors, zorder=3)
        flagged = abs(values-level) > band
        ax.scatter(np.asarray(centres)[flagged], values[flagged],
                   facecolors='none', edgecolors=RED, s=60, zorder=4)
        ax.set(xlabel='Segment centre [day]', ylabel=label)
    cov_ax, acf_ax = (fig.add_subplot(grid[2, c]) for c in range(2))
    lag = np.arange(st['M']+1)*orbit.dt_s/3600
    for cov, color in zip(st['G'], colors):
        cov_ax.plot(lag, cov, '.-', color=color)
        if cov[0] > 0:
            acf_ax.plot(lag[1:], cov[1:]/cov[0], '.-', color=color)
    for ax, label in ((cov_ax, 'Autocovariance [arcsec²]'), (acf_ax, 'ACF')):
        ax.axhline(0, color='#8C8C8C', lw=.8)
        ax.set(xlabel='Lag [hour]', ylabel=label)
    finish(fig, out, f'{split}_stationarity_example',
           'Read from the continuous record to the segment moments and then to lag dependence.',
           'Segment colors carry through all panels. Red rings mark estimates outside the approximate stationarity reference bands.')


@plt.rc_context(FIGURE_STYLE)
def angle_segments(orbit, offsets, rows, seeds, split, out):
    hours = orbit.dt_s/3600
    colors = plt.cm.viridis(np.linspace(.08, .87, 4))
    for angle, name in enumerate(ANGLE_NAMES):
        fig, axes = plt.subplots(4, 3, figsize=(12, 9))
        for site, column in enumerate(axes.T):
            c = 2*site+angle
            row = rows[c]
            arc = row['arc']
            start, stop = longest_bounds(offsets[arc, :, c])
            column[0].set_title(f'LSO {site+1} · Seed {seeds[arc]}')
            if row['adf_p'] is None:
                column[0].text(.5, .5, 'Too few consecutive samples',
                               transform=column[0].transAxes, ha='center')
                continue
            stats = segment_stats(offsets[arc, start:stop, c])
            centres = (start+(np.arange(4)+.5)*stats['L']-.5)*hours/24
            for ax, moment, error in zip(column[:2], ('mu', 'var'), ('se_mu', 'se_var')):
                estimates = stats[moment]
                level, band = estimates.mean(), 1.96*stats[error]
                marked = abs(estimates-level) > band
                ax.axhspan(level-band, level+band, color='grey', alpha=.16)
                ax.axhline(level, color='grey', lw=.8)
                ax.plot(centres, estimates, 'o-', color=BLUE, ms=4)
                ax.plot(centres[marked], estimates[marked], 'o', mfc='none', mec=RED, ms=8)
            lag = np.arange(stats['M']+1)*hours
            for i, (cov, color) in enumerate(zip(stats['G'], colors), 1):
                column[2].plot(lag, cov, 'o-', color=color, ms=3, label=f'Segment {i}')
                if cov[0] > 0:
                    column[3].plot(lag[1:], cov[1:]/cov[0], 'o-', color=color, ms=3)
            column[1].set_xlabel('Segment centre [day]')
            column[3].set_xlabel('Lag [hour]')
            for ax in column[2:]:
                ax.axhline(0, color='grey', lw=.7)
        for ax, label in zip(axes[:, 0], ('Mean [arcsec]', 'Variance [arcsec²]',
                                           'Autocovariance [arcsec²]', 'ACF')):
            ax.set_ylabel(label)
        if axes[2, 0].get_legend_handles_labels()[0]:
            axes[2, 0].legend(fontsize=7, ncol=2)
        fig.suptitle(name)
        finish(fig, out, f'{split}_angle_segments_{angle+1}',
               'Compare the four consecutive subsegments of each longest visible run, following Studio 6.',
               'Red rings mark values outside the approximate correlation-aware 95% bands. The autocovariance and normalized ACF show how lag structure changes between segments.')

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for site, ax in enumerate(axes):
        arc = rows[2*site]['arc']
        pair = offsets[arc, :, 2*site:2*site+2]
        start, stop = longest_bounds(np.where(np.isfinite(pair).all(axis=1), pair[:, 0], np.nan))
        length = (stop-start)//4
        ax.set(title=f'LSO {site+1} · Seed {seeds[arc]}', xlabel='Lag [hour]')
        if length < 4:
            ax.text(.5, .5, 'Too few paired samples', transform=ax.transAxes, ha='center')
            continue
        lags = np.arange(-(length//4), length//4+1)
        for i, color in enumerate(colors):
            x, y = pair[start+i*length:start+(i+1)*length].T
            x, y = x-x.mean(), y-y.mean()
            scale = np.linalg.norm(x)*np.linalg.norm(y)
            if scale > 0:
                ccf = signal.correlate(y, x)[length-1+lags]/scale
                ax.plot(lags*hours, ccf, 'o-', color=color, ms=3, label=f'Segment {i+1}')
        ax.axhline(0, color='grey', lw=.7)
        ax.axvline(0, color='grey', lw=.7, ls=':')
    axes[0].set_ylabel('Inter-angle CCF')
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=7, ncol=2)
    finish(fig, out, f'{split}_angle_ccf',
           'Compare right ascension and declination cross-correlation across four paired segments.',
           'Positive lags put right ascension first. Segment-to-segment changes indicate changes in the joint lag structure.')


def angle_welch(commands, offsets, fs, length):
    """Fit matched command–angle spectra without spanning missing observations."""
    results = []
    for channel in range(offsets.shape[-1]):
        u, y = [], []
        for arc, angles in enumerate(offsets[:, :-1, channel]):
            for start, stop in visible_runs(angles):
                for k in range(start, stop-length+1, length):
                    u.append(commands[arc, k:k+length])
                    y.append(angles[k:k+length, None])
        results.append(welch_bundle(np.asarray(u), np.asarray(y), fs, length, overlap=0.)
                       if u else None)
    return results


def coherence_rows(channels, threshold):
    """Summarize supported, positive-frequency bins and their actual locations."""
    for label, spec, channel in channels:
        if spec is None:
            yield label, '0', '—', '—', '—'
            continue
        joint = spec['multiple_coherence'][1:, channel]
        bins = np.isfinite(joint)
        if not bins.any():
            yield label, str(spec['segments']), '—', '—', '—'
            continue
        pair = spec['coherence'][1:, channel][bins].max()
        high = spec['f'][1:][joint >= threshold]*86400
        frequencies = ', '.join(f'{f:.2f}' for f in high)
        yield label, str(spec['segments']), f'{pair:.2f}', f'{np.nanmax(joint):.2f}', frequencies or 'None'


def _screened_response(gain, phase, f, response, joint, threshold, color, label=None):
    good = joint >= threshold
    degrees = np.angle(response, deg=True)
    gain.semilogy(f, abs(response), color='.72', lw=.8)
    phase.plot(f, degrees, '.', color='.65', ms=3)
    gain.semilogy(f[good], abs(response[good]), 'o', ms=4, color=color, label=label)
    phase.plot(f[good], degrees[good], 'o', ms=4, color=color)


@plt.rc_context(FIGURE_STYLE)
def navigation_frf(spec, threshold, out):
    f = spec['f'][1:]*86400
    fig, axes = plt.subplots(3, 3, figsize=(10, 6.2), sharex=True)
    for c, (gain, phase, coherence) in enumerate(axes.T):
        axis = 'XYZ'[c]
        joint = spec['multiple_coherence'][1:, c]
        pair = spec['coherence'][1:, c, c]
        _screened_response(gain, phase, f, spec['H'][1:, c, c], joint, threshold, BLUE)
        gain.set_title(f'{axis} burn → {axis} position')
        phase.set(ylim=(-190, 190), yticks=(-180, 0, 180))
        coherence.plot(f, pair, '.--', color=BLUE, label='Same-axis pair')
        coherence.plot(f, joint, 'o-', color='black', ms=3, label='All burn axes')
        coherence.axhline(threshold, color=RED, ls=':', lw=.8, label=f'{threshold:g} screen')
        coherence.set(xlabel='Frequency [cycles/day]', ylim=(0, 1.05))
    for ax, label in zip(axes[:, 0], ('Gain [km/(m/s)]', 'Wrapped phase [deg]', 'Coherence')):
        ax.set_ylabel(label)
    axes[2, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(f'{spec["length"]}-sample Hann windows · {spec["segments"]} averages · '
                 f'{f[0]:.3f} cycles/day bin spacing')
    finish(fig, out, '04_frf_phase_coherence',
           'Compare each same-axis frequency response with pairwise and multiple coherence on a common frequency axis.',
           'Colored markers indicate bins where the three-input fit meets the joint coherence screen. An individual burn-axis response can still be uncertain at those bins.')


@plt.rc_context(FIGURE_STYLE)
def measured_frf(spectra, length, fs, threshold, out):
    for c, angle in enumerate(ANGLE_NAMES):
        fig, axes = plt.subplots(4, 3, figsize=(10, 7.6), sharex=True)
        for site, column in enumerate(axes.T):
            spec = spectra[2*site+c]
            column[0].set_title(f'LSO {site+1}')
            if spec is None:
                column[0].text(.5, .5, 'No visible windows', transform=column[0].transAxes, ha='center')
                continue
            column[0].set_title(f'LSO {site+1} · {spec["segments"]} windows')
            f = spec['f'][1:]*86400
            joint = spec['multiple_coherence'][1:, 0]
            column[0].semilogy(f, spec['syy'][1:, 0]/86400, '.-', color=BLUE)
            for j, color in enumerate(COLORS):
                response = spec['H'][1:, 0, j]
                _screened_response(column[1], column[2], f, response, joint, threshold, color)
                column[3].plot(f, spec['coherence'][1:, 0, j], '.--', color=color, label='XYZ'[j])
            column[3].plot(f, joint, 'o-', ms=3, color='black', label='All axes')
            column[3].axhline(threshold, color='grey', ls='--', lw=.8)
        for column in axes.T:
            column[2].set_ylim(-190, 190)
            column[3].set(xlabel='Frequency [cycles/day]', ylim=(0, 1.04))
        if axes[3, 0].get_legend_handles_labels()[0]:
            axes[3, 0].legend(fontsize=7, ncol=2, frameon=False)
        for ax, label in zip(axes[:, 0], ('Angle PSD [arcsec²/(cycle/day)]',
                                           'Gain [arcsec/(m/s)]', 'Wrapped phase [deg]', 'Coherence')):
            ax.set_ylabel(label)
        fig.suptitle(f'{angle} · {length}-sample Hann windows · {86400*fs/length:.3f} cycles/day')
        finish(fig, out, f'welch_measured_angles_{c+1}',
               'Estimate the measured-angle PSD and the three-input FRF from matched, disjoint Hann windows.',
               'Each site samples different phases. Colored gain and phase markers indicate bins above the joint coherence screen. Short records yield uncertain coherence, especially at LSO 2.')


@plt.rc_context(FIGURE_STYLE)
def residual_checks(reports, split, alpha, out):
    channels = next(iter(reports.values()))['acf'].shape[1]
    fig, axes = plt.subplots(channels, len(reports), figsize=(8.5, 8),
                             sharex=True, sharey=True, squeeze=False)
    results = []
    for j, (name, report) in enumerate(reports.items()):
        acf_bounds, _ = correlation_bounds(report, alpha)
        rejects = np.count_nonzero(report['ljung_box_holm_p'] < alpha)
        eligible = report['eligible_whiteness_tests']
        axes[0, j].set_title(f'{name} · Ljung–Box {rejects}/{eligible} rejected')
        lag = np.arange(1, report['lags']+1)
        for c, ax in enumerate(axes[:, j]):
            acf = report['acf'][:, c]
            band = acf_bounds[:, c]
            ax.fill_between(lag, -band, band, color='grey', alpha=.17)
            ax.vlines(lag, 0, acf, color=BLUE, lw=1.4)
            ax.axhline(0, color='grey', lw=.7)
            if j == 0:
                ax.set_ylabel(f'ACF coord. {c+1}')
        axes[-1, j].set_xlabel('Innovation lag [samples]')
        results.append(f'{name}: {rejects}/{eligible} rejected')
    fig.suptitle('H · Innovation autocorrelation')
    finish(fig, out, f'{split}_innovation_acf',
           'Check H by plotting standardized innovation ACF with approximate pointwise white-noise bounds.',
           'The formal decision uses Ljung–Box on contiguous runs with Holm adjustment. ' + '. '.join(results) + '.')

    fig, axes = plt.subplots(channels, len(reports), figsize=(8.5, 8),
                             sharex=True, sharey=True, squeeze=False)
    for j, (name, report) in enumerate(reports.items()):
        _, ccf_bounds = correlation_bounds(report, alpha)
        p = report['ccf_global_p']
        axes[0, j].set_title(f'{name} · CCF screen p = ' + ('—' if p is None else f'{p:.3g}'))
        delay = np.arange(1, report['lags']+2)
        for c, ax in enumerate(axes[:, j]):
            band = ccf_bounds[:, c, 0]
            ax.fill_between(delay, -band, band, color='grey', alpha=.17)
            for k, color in enumerate(COLORS):
                shift = delay + .16*(k-1)
                values = report['ccf'][:, c, k]
                ax.vlines(shift, 0, values, color=color, lw=.9)
                ax.plot(shift, values, '.', ms=3, color=color, label='XYZ'[k])
            ax.axhline(0, color='grey', lw=.7)
            if j == 0:
                ax.set_ylabel(f'CCF coord. {c+1}')
        axes[-1, j].set_xlabel('Command-to-innovation delay [samples]')
    axes[0, 0].legend(title='Burn axis', fontsize=7, ncol=3)
    fig.suptitle('G · Past burn–innovation cross-correlation')
    finish(fig, out, f'{split}_command_innovation_ccf',
           'Check G by plotting each commanded axis against the standardized innovations at its actual delay.',
           'Compare stems with the simultaneous limit from the maximum CCF screen. The first delay pairs u[k] with ε[k+1].')
