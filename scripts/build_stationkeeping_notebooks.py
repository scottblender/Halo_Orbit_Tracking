"""Build concise LSO-based course notebooks with live purpose/result captions."""
import argparse
from pathlib import Path
import nbformat as nb
ROOT=Path(__file__).resolve().parents[1]


def notebook(cells):
    n=nb.v4.new_notebook()
    n.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    n.cells=[nb.v4.new_markdown_cell(t.strip()) if k=='md' else nb.v4.new_code_cell(t.strip()) for k,t in cells]
    return n


SETUP = '''
from pathlib import Path
import json
import numpy as np
from IPython.display import display, Markdown
import matplotlib.pyplot as plt
from halo_tracking import stationkeeping as physics
from halo_tracking import lso_stationkeeping as sk
from halo_tracking import stationkeeping_diagnostics as sd
from halo_tracking import lso_diagnostics as ld
from halo_tracking import lso_report_plots as plots
from halo_tracking import lso_course_plots as course
from halo_tracking import lso_evidence as evidence
ROOT=Path.cwd()
if not (ROOT/'configs').exists(): ROOT=ROOT.parent
OUT=ROOT/'artifacts'/'stationkeeping'
OUT.mkdir(parents=True,exist_ok=True)
COHERENCE_HEADERS = ['Output', 'Windows', 'Peak pairwise', 'Peak multiple',
                     'Multiple coherence ≥ screen [cycles/day]']
plt.rcParams.update(course.FIGURE_STYLE)
def table(headers,rows):
    display(Markdown('| '+' | '.join(headers)+' |\\n| '+' | '.join(['---']*len(headers))+' |\\n'+
                     '\\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)))

def p_value(value):
    return '—' if value is None else f'{value:.3g}'

def residual_decision(report, alpha):
    acf_limit, ccf_limit = ld.correlation_bounds(report, alpha)
    p = report['ccf_global_p']
    ccf_count = int(np.count_nonzero(abs(report['ccf']) > ccf_limit))
    acf_count = int(np.count_nonzero(abs(report['acf']) > acf_limit))
    adjusted = report['ljung_box_holm_p']
    eligible = report['eligible_whiteness_tests']
    rejected = int(np.count_nonzero(adjusted < alpha))
    g = ('Insufficient supported pairs' if p is None else
         'Detectable burn–innovation correlation' if p < alpha else
         'No detectable burn–innovation correlation')
    h = ('Insufficient contiguous runs' if not eligible else
         'Detectable serial dependence' if rejected else 'No detectable serial dependence')
    return dict(g_p=p, ccf_crossings=ccf_count, acf_crossings=acf_count, rejects=rejected,
                eligible=eligible, g=g, h=h, max_command_lag_samples=report['lags']+1)

def residual_table(reports, alpha):
    rows = {model: residual_decision(report, alpha) for model, report in reports.items()}
    table(['Model', 'G: CCF crossings', 'G: screen p', 'H: pointwise ACF crossings',
           'H: adjusted Ljung–Box rejections'],
          [(model, d['ccf_crossings'], p_value(d['g_p']), d['acf_crossings'],
            f"{d['rejects']}/{d['eligible']}") for model, d in rows.items()])
    for model, d in rows.items():
        display(Markdown(f"**{model}.** G: {d['g'].lower()}. H: {d['h'].lower()}."))
    return rows
'''



MEASURED_WELCH = '''
fs = 1/orbit.dt_s
length = orbit.settings['welch_length']
short = max(4, length//2)
training_offsets = sk.measured_angle_offsets(orbit, training)
angle_spectra = {L: course.angle_welch(training.u, training_offsets, fs, L)
                 for L in sorted({short, length})}
table(['Angle', *[f'{L} samples: windows / supported nonzero bins' for L in angle_spectra]],
      [(f'LSO {c//2+1} {("α", "δ")[c%2]}',
        *[f"{q[c]['segments']} / {np.count_nonzero(q[c]['supported'][1:])}"
           if q[c] is not None else '0 / 0' for q in angle_spectra.values()])
       for c in range(training_offsets.shape[-1])])
threshold = orbit.settings['coherence_threshold']
table(COHERENCE_HEADERS, course.coherence_rows(
    [(f'LSO {c//2+1} {("α", "δ")[c%2]} · {L} samples', q, 0)
     for L, channels in angle_spectra.items() for c, q in enumerate(channels)], threshold))

'''

MEASURED_WELCH_TEXT = r'''
### Measured-angle Welch spectra and FRF

Following Studios 7–8 and Lecture 8, estimate the MIMO response separately for each visible angle. Matched Hann windows stay within uninterrupted runs. Pair the pre-burn angle at epoch $k$ with command $u_k$ to retain the physical delay. Short windows give more visible windows at the expense of frequency resolution. These PSD, gain, phase and coherence estimates summarize the sampled phases of the orbit. Short visibility intervals can leave much less averaging at one site than at another. The 16-sample plots use the windows that all sites can supply. The table also includes the longer-window estimates, so you can compare the frequencies and the amount of averaging before interpreting any peak.
'''


COHERENCE_TEXT = r'''
### Where the commands explain output power

Pairwise magnitude-squared coherence compares one command axis with one output. Multiple coherence uses all three command axes together. At frequency $f$, the fraction of the estimated output PSD accounted for by the best linear spectral fit is

$$\gamma^2_{y\mid\mathbf u}(f)=
\frac{S_{y\mathbf u}(f)S_{\mathbf u\mathbf u}(f)^{-1}S_{\mathbf u y}(f)}{S_{yy}(f)}.$$

Read the black curve against the 0.8 screening line. For example, 0.8 means the linear spectral fit accounts for 80% of the estimated output power at that bin in these windows. The table lists the frequencies that meet the screen. This is a descriptive, finite-record estimate for the sampled phases. With few averaged windows, fitted coherence can be high by chance, especially when fitting three inputs. Initial departures, sensor noise, and phase-varying response can all contribute to output power outside the linear fit. High joint coherence does not tell us which single command axis is responsible.
'''

NAVIGATION_COHERENCE = '''
threshold = orbit.settings['coherence_threshold']
table(COHERENCE_HEADERS, course.coherence_rows(
    [(f'{axis} position · {q["length"]} samples', q, c)
     for q in (spec, spectra[orbit.n]) for c, axis in enumerate('XYZ')], threshold))

'''

INTRO = [
('md', r'''
# 1. What do the LSO measurements tell us about halo-orbit station-keeping?

A near-rectilinear halo orbit (NRHO) is a repeating path near the Moon. Small position and velocity errors can grow from one orbit to the next. Three simulated **lunar surface observatories (LSOs)** measure the direction of the spacecraft. The estimator uses these angles and previous burn commands to infer the spacecraft's departure. The station-keeping planner then chooses when to burn and how much velocity to change to stay within **10 km** and **0.1 m/s** of the reference orbit.

| Signal | What it means |
| --- | --- |
| Input $u_k$ | Commanded three-axis velocity change $\Delta v$, in m/s |
| Measured output $z_{j,k}$ | Right ascension ($\alpha$) and declination ($\delta$) from visible LSO $j$ |
| Estimated state $e_k$ | Three position and three velocity departures from the planned orbit |

The identification data use independent, randomized open-loop burn commands to excite the three axes. The observation at epoch $k$ comes before burn $u_k$. Its first effect on a sampled angle can appear at $k+1$. The annual closed-loop guidance experiment uses a planner to select commands from the estimated departure.

## 1. Experiment — excitation, sensors, and sampling

Following Lecture 2, define the commanded burn as the input and the visible LSO angles as the measured output. The physics supplies the state transitions and sightline map. Notebook 02 estimates the unknown actuator gains. The one-orbit records use independent commands on three axes. Check the cadence, line-of-sight coverage, stationarity, and spectral support before assigning a model structure. Trajectories keep their own starting state, time axis, and visibility gaps.
'''),
('code', SETUP+'''
orbit,data=sk.prepare_study(ROOT,OUT/'data')
training=data['training']
table(['Split','Independent trajectories','Seed range'],[(n,len(r.seeds),f'{r.seeds[0]}–{r.seeds[-1]}') for n,r in data.items()])
print(f'LSO angle noise: {orbit.cfg["measurement"]["angle_sigma_arcsec"]:g} arcsec. Uniform cadence: {orbit.dt_s/3600:.2f} hour.')
table(['Site','Latitude [deg]','East longitude [deg]'],
      [(site['site']['name'],site['site']['latitude_deg'],site['site']['longitude_east_deg'])
       for site in orbit.sites])
evidence.open_loop_diagram(orbit, OUT/'figures')
plots.lso_measurements(orbit,training,OUT/'figures')
'''),
('md', r'''
### Stationarity of the observed angle offsets

Subtract the ideal angle on the reference orbit before testing. The resulting measured offset still includes real departure in the simulation and sensor noise. For each LSO angle we use its longest uninterrupted **training** record and show the seed, sample count and four-segment mean and variance checks. Gaps remain missing. Following Studio 6 and Lecture 6, compare the across-trajectory mean $\mu[t]$, standard deviation $\sigma[t]$ and paired-angle covariance by orbital epoch. Plot each selected run's four segment means, variances, autocovariance and ACF. The inter-angle CCF compares the joint lag structure over those segments.

ADF tests a unit-root null and KPSS tests a level-stationarity null. At 5%, rejecting ADF while retaining KPSS supports a constant level. A KPSS rejection is evidence against a constant level. ADF and KPSS describe these records. The orbital model's phase dependence is evaluated separately using the response to burns.
'''),
('code', '''
offsets = sk.measured_angle_offsets(orbit, training)
angle_checks = ld.stationarity_rows(offsets)
course.stationarity_example(orbit, offsets, angle_checks, training.seeds, 'training', OUT/'figures')
table(['Measured offset','Training seed','Consecutive samples','ADF p','KPSS p*',
       'Mean flags / 4','Variance flags / 4','Joint reading'],
      [(r['channel'],training.seeds[r['arc']],r['contiguous_samples'],p_value(r['adf_p']),
        p_value(r['kpss_p']),r.get('mean_flags','—'),r.get('variance_flags','—'),r['reading'])
       for r in angle_checks])
print('* KPSS reports table bounds for extreme p-values. Segment flags use the approximate 95% bands.')
display(Markdown('**Read the worked example.** The LSO 1 declination record changes level and spread. '
                 'KPSS rejects a constant level for this training run. The other channels have '
                 'different outcomes, so the table gives a separate reading for each visible run.'))
evidence.measurement_moments(orbit, offsets, 'training', OUT/'figures')
course.sky_plane_comparison(orbit, offsets, 'training', OUT/'figures')
(OUT/'training_angle_stationarity.json').write_text(json.dumps(angle_checks,indent=2)+'\\n')
'''),
('md', r'''
### Nonparametric check of excitation and response

Following Studios 7–8, use Hann windows with 50% overlap. Pool windows within separate trajectories using the same sample cadence. The multi-input, multi-output frequency response (FRF) estimate is $\hat G_{\mathrm{nav}}=\hat S_{yu}\hat S_{uu}^{-1}$. Here $y$ is the LSO-derived state estimate. The FRF therefore includes filtering and coast intervals, and describes the command-to-navigation path. The physical command-to-angle path also depends on orbital phase and which LSOs are in view.

Check the spectral resolution, the number of averaged windows, conditioning of the three-input spectrum and coherence. Pairwise coherence indicates where a single command axis and the corresponding estimated position tend to vary together at the same frequency. The 0.8 threshold is an exploratory screen. Because the experiment spans a phase-varying orbit, use these plots to assess excitation and repeatable frequency content over the sampled records.
'''),
('code', '''
s=orbit.settings
windows = sorted({orbit.n//8,orbit.n//4,orbit.n//2,orbit.n,s['welch_length']})
spectra = {L:sd.welch_bundle(training.u,training.y[:,:-1],1/orbit.dt_s,L)
           for L in windows}
spec=spectra[s['welch_length']]
table(['Window samples','Resolution [cycles/day]','Averaged windows','Supported nonzero bins'],
      [(L,f"{86400/(orbit.dt_s*L):.3g}",q['segments'],
        f"{np.sum(q['supported'][1:])}/{len(q['supported'])-1}") for L,q in spectra.items()])
cycle_per_day=86400/(orbit.n*orbit.dt_s)
display(Markdown(f"**Resolution and support.** The orbital fundamental is {cycle_per_day:.3f} cycles/day. "
                 f"The {spec['length']}-sample window resolves {86400/(orbit.dt_s*spec['length']):.3f} "
                 "cycles/day, so use it to examine broader frequency content. "
                 "A full-orbit window resolves the fundamental with one window per trajectory."))

'''),
('md', COHERENCE_TEXT),
('code', NAVIGATION_COHERENCE),
('md', MEASURED_WELCH_TEXT),
('code', MEASURED_WELCH),
('md', r'''
### What limits the burn-to-angle coherence?

Use LSO 1 declination, the same channel as the worked stationarity example. Replay each training trajectory with its original initial state and zero burns. Evaluate ideal angles for both trajectories at the original observed epochs. This keeps the visibility and Welch windows identical. The plotted burn contribution is the commanded noiseless angle minus the matched no-burn angle. The initial-departure contribution is the no-burn angle minus the nominal angle. The sensor noise is measured minus noiseless at the actual simulated spacecraft state.

Read the PSD and coherence together. The initial-departure PSD shows how much power is present even when commands are zero. The isolated burn response still moves through a phase-dependent orbit and sightline, so a pooled same-frequency linear fit can leave burn-driven power unexplained. High or low coherence describes that fit over these windows.
'''),
('code', '''
matched_angles = evidence.matched_angle_records(orbit, training)
evidence.burn_explanation(orbit, training.u, matched_angles, short, threshold, OUT/'figures')
'''),
('md', r'''
## 2. Structure — burn and noise paths

The deterministic burn-response path **$G$** runs from commanded $\Delta v$ through the actuator gains, orbit dynamics and sightline geometry to the measured angles. At a given phase, the ideal angular response changes as the spacecraft moves and the LSO view changes.

$$z_{j,k}=h_j(t_k,x_k)+v_{j,k}$$

The noise path **$H$** includes additive sensor noise $v_{j,k}$. The simulator adds independent, zero-mean Gaussian noise with a standard deviation of 1 arcsecond to each ideal angle, then masks invisible observations. The filter also allows uncertainty in state propagation. A state disturbance can carry into future angles. Independent sensor draws describe the simulated sensor, while the filter's innovations reveal how well the full predictor accounts for expected errors.

The simulator uses nonlinear orbit dynamics and a nonlinear angle observation map. The predictor linearizes about the nominal orbit. Keep the state-transition and observation matrices indexed by phase, and use the visible angle rows at each epoch.
'''),
('code', '''
plots.diagram(orbit,OUT/'figures')
'''),
('md', r'''
### Verify the simulated sensor noise

The experiment injects independent, zero-mean noise after the line-of-sight calculation. This simulator-only comparison recovers those draws by subtracting the ideal angle at the known true state. The raw measured offset can have serial structure from the trajectory even when the additive sensor noise is white. For an observed system, whiteness of fitted innovations alone cannot identify the physical point of noise entry.
'''),
('code', '''
evidence.sensor_noise_acf(matched_angles, orbit.sigma_angle / sk.ARCSEC,
                          orbit.settings['residual_lags'], OUT/'figures')
'''),
('md', r'''
### Check the physical response

Compare the response to the same 1 mm/s impulse near the minimum and maximum sampled lunar ranges. Read both panels on the same displacement and elapsed-time scales. Compare the nonlinear propagation and state-transition prediction across departure amplitudes. Compute the Floquet multipliers from the one-orbit product of the state-transition matrices. A multiplier with magnitude above one identifies local open-loop growth.
'''),
('code', '''
diagnostics=physics.finite_horizon_diagnostics(orbit)
evidence.matched_impulses(orbit, OUT/'figures')
plots.structure(diagnostics,OUT/'figures')
np.savez_compressed(OUT/'structure_diagnostics.npz',**diagnostics)
'''),
('md', r'''
## 3. Orders — start with the physics state

Use six departure states, three position and three velocity components. The burn starts affecting the sampled output one epoch after it is commanded. The unit-gain baseline fixes all three gains at one, so this notebook estimates zero actuator coefficients. The state dimension and sample timing come from the orbit model and experiment. Notebook 02 compares the complexity of the gain parameterization using BIC and independent validation trajectories.

## 4. Estimate — run the unit-gain predictor

Run the LSO filter with the physical state-transition and observation maps. It updates the state when angles are visible and propagates it through gaps. The training state plots describe the reconstructed departure. They provide an additional stationarity check alongside the observed-angle results.
'''),
('code', '''
plots.inputs_outputs(orbit,training,OUT/'figures')
names=['r x','r y','r z','v x','v y','v z']
stationarity_rows=[sd.stationarity(training.y[0,:,c],names[c]) for c in range(6)]
table(['Channel','ADF p','KPSS p*','Joint reading'],[(r['channel'],f"{r['adf_p']:.3g}",f"{r['kpss_p']:.3g}",r['reading']) for r in stationarity_rows])
print('* KPSS table-bound warnings are retained in the saved report.')
(OUT/'stationarity.json').write_text(json.dumps(stationarity_rows,indent=2)+'\\n')
plots.stationarity(orbit,training,stationarity_rows,OUT/'figures')
'''),
('md', r'''
## 5. Validate — held-out baseline innovations

Use the physics-based STM with unit actuator gains on independent **validation** trajectories for a baseline. An innovation is the observed angle minus its one-step prediction. Scale the innovations jointly with the predicted covariance before applying two course checks.

- **$G$:** Compare past commands and innovations at their actual lags. Detectable correlation indicates that the predictor leaves some burn-related signal in the errors.
- **$H$:** Use Ljung–Box on the longest eligible contiguous runs and adjust the whiteness tests together with Holm's method. Detectable serial dependence means that the predictor leaves some time structure, which can reflect dynamics, measurement geometry or the noise model.

We keep visibility gaps and trajectory boundaries. The maximum-correlation screen redraws open-loop commands while holding the observed mask and innovations fixed. Read the table at α = 0.05. A G crossing means a CCF stem exceeds the simultaneous limit. For H, the pointwise ACF crossing count is descriptive and the Holm-adjusted Ljung–Box rejections determine the test decision. This is a benchmark on the validation set before Notebook 02 fits gains and uses the independent test set.
'''),
('code', '''
validation=data['validation']
baseline=sk.predict(orbit,validation,np.ones(3))
baseline_report=ld.residual_report(baseline['standardized'],validation.u,s['residual_lags'])
residual_table({'Unit-gain baseline': baseline_report}, s['alpha'])
'''),
('md', r'''
## 6. Use the model — assess uncontrolled departure

Propagate the same small initial departure continuously for **up to 24 orbits**, stopping at a declared 20,000 km departure cutoff or integration failure. Only the reference repeats. The spacecraft is never reset. A 3D Moon-centred orbit view shows the reference path, Moon and LSO locations. Its legend sits outside the plotting axes, alongside position and velocity growth panels.
'''),
('code', '''
no_day,no_y,no_summary=sk.uncontrolled(orbit)
plots.geometry_growth(orbit,no_day,no_y,no_summary,OUT/'figures')
np.savez_compressed(OUT/'uncontrolled.npz',day=no_day,output=no_y)
(OUT/'uncontrolled_summary.json').write_text(json.dumps(no_summary,indent=2)+'\\n')
'''),
('md', r'''
### Conclusion and identification-loop decision

**Experiment.** Segment and ensemble checks show phase-dependent statistics in the observed records. ADF and KPSS differ by channel and describe the available runs. In the main Welch windows, multiple coherence stays below 0.8. The isolated crossings in longer windows use eight averages and provide tentative frequency-domain evidence. For LSO 1 declination, the matched replay finds that burns dominate the lowest plotted frequency bin. Peak multiple coherence is about 0.32 both before and after isolating the burns. The physical effect of the commands can be large even when a pooled same-frequency linear fit explains little of the measured power.

**Structure and orders.** Nonlinear propagation and sightline geometry motivate a phase-dependent six-state predictor. The local impulse sensitivity varies with phase, and the dominant Floquet multiplier has magnitude about 3.05. Those are direct checks of time variation and open-loop instability. They answer different questions from stationarity of the observed angles.

**Validation and use.** The simulator injects white noise at the sensor. The truth-subtracted noise comparison checks that procedure, and the unit-gain baseline leaves no detectable burn-related or serial structure in the eligible validation innovations at the tested lags. It is a reference for identifying the gains in Notebook 02. The uncontrolled propagation motivates corrective burns. For a reliable single frequency-response description, return to the experiment and collect more independent excitation records over comparable phase intervals.
'''),
('code', '''
response=np.linalg.norm(diagnostics['impulse_sensitivity'],axis=(1,2))
radius=float(abs(diagnostics['multipliers']).max())
amplitude = diagnostics['amplitudes_km']
error = np.median(diagnostics['linearity_relative_error'], axis=1)
nonstationary = ', '.join(r['channel'] for r in angle_checks
                          if r['kpss_p'] is not None and r['kpss_p'] < .05)
display(Markdown(f'**Nonlinearity.** The median dimensionless STM mismatch across phases '
                 f'changes from {error[0]:.2e} at {amplitude[0]:g} km to '
                 f'{error[-1]:.2e} at {amplitude[-1]:g} km perturbation scale.'))
display(Markdown(f'**Measured angles.** KPSS rejects level stationarity at 5% for '
                 f'{nonstationary or "no angles in the selected runs"}.'))
support=sum(r['adf_p']<.05 and r['kpss_p']>=.05 for r in stationarity_rows)
display(Markdown(f'**Observed evidence:** horizon sensitivity varies by a factor of {response.max()/response.min():.2g} across phase, the largest one-orbit multiplier is {radius:.3g}, and {support}/6 reconstructed state channels give the ADF/KPSS combination supporting level stationarity.'))
display(Markdown('**Stability conclusion:** '+('the multiplier outside the unit circle identifies a locally unstable mode, and the extended uncontrolled trajectory shows its finite-time consequences.' if radius>1.001 else 'these multiplier calculations do not robustly resolve instability.')))
'''),
('md', r'''
## Supporting channel figures

The full channel plots give the context for the worked examples and use the same visibility and spectral conventions.
'''),
('code', '''
course.ensemble_moments(orbit, offsets, 'training', OUT/'figures')
course.angle_segments(orbit, offsets, angle_checks, training.seeds, 'training', OUT/'figures')
plots.spectra(orbit, spec, OUT/'figures')
course.navigation_frf(spec, threshold, OUT/'figures')
course.measured_frf(angle_spectra[short], short, fs, threshold, OUT/'figures')
''')]


MODEL = [
('md', r'''
# 2. Can lunar angle measurements support halo-orbit station-keeping?

Three simulated **lunar surface observatories (LSOs)** track a spacecraft in a near-rectilinear halo orbit (NRHO). Each visible LSO reports two line-of-sight angles: right ascension ($\alpha$) and declination ($\delta$). The estimator combines these observations with past burn commands to infer the spacecraft's **position and velocity departure** from the reference orbit. The planner uses that estimate to choose the timing and three-axis velocity change ($\Delta v$) of a corrective burn. The corridor allows up to **10 km** of position departure and **0.1 m/s** of velocity departure.

## 1. Experiment — excitation, sensors, and sampling

Use eight open-loop training trajectories, four validation trajectories, and four final test trajectories. Commands excite the three burn axes independently. The sensors return right ascension and declination only while each site is visible. Notebook 01 establishes nonstationary angle statistics, weak pooled coherence, and a phase-dependent impulse response. Here we estimate burn gains on the training arcs, use validation to compare orders, and reserve the test arcs for the final prediction and residual checks.
'''),
('code', SETUP+'''
orbit,data=sk.restore_study(ROOT,OUT/'data')
alpha = orbit.settings['alpha']
table(['Split','Independent trajectories','Seed range'],
      [(name,len(rec.seeds),f'{rec.seeds[0]}–{rec.seeds[-1]}')
       for name,rec in data.items()])
print(f'Measurement cadence: {orbit.dt_s/3600:.2f} hours. Independent sensor noise: '
      f'{orbit.cfg["measurement"]["angle_sigma_arcsec"]:g} arcsec per angle.')
'''),
('md', r'''
## 2. Structure — burn and noise paths


- **Burn path ($G$).** The commanded burn $u_k$ changes velocity through actuator gains $g(\phi_k)$. Gravity propagates the resulting departure $e$ and the LSO geometry maps it to angles. The LSO measurement at epoch $k$ comes before the burn at $k$, so the first affected sampled angle is at $k+1$.
- **Noise path ($H$).** The simulator adds independent Gaussian sensor noise ($1$ arcsec standard deviation) to each ideal angle and then applies the visibility mask. The filter also allows state prediction uncertainty through $Q$, including burn uncertainty in the annual extended filter. A state disturbance can propagate into future angles, even when the sensor noise itself is white.

$$
e_{k+1}=A_k e_k+B_k\operatorname{diag}(g(\phi_k))u_k+w_k,\qquad
z_{j,k}-\bar z_{j,k}\approx C_{j,k}e_k+v_{j,k}.
$$

$A_k$ is the state-transition matrix (STM) that propagates a small departure for one sample. $B_k$ maps the burn through that step. $C_{j,k}$ is the local slope of the sightline angles with respect to the departure. The filter uses only its visible rows. The nonlinear simulation supplies the spacecraft truth for scoring and generating synthetic observations. The fit uses the measured angles and commands. A grey box is appropriate because the orbit and sensor geometry give $A_k$, $B_k$ and $C_{j,k}$ directly, leaving the actuator gains to be estimated from data.
'''),
('md', r'''
## 3. Orders — compare the gain parameterizations

Keep the physical six-state dimension and one-sample burn-to-angle timing in all candidates. Compare the complexity of the gain law with **3 coefficients** for global gains, **9** for three phase windows, and **18** for six phase windows. The periodic laws interpolate between phase knots with wraparound. All candidates use the same phase-dependent state-transition and measurement geometry.

Compare unsmoothed fits on the same training epochs by nominal BIC. The criterion is $2J+d\log N$, where $J$ is half the standardized innovation sum of squares, $d$ is the gain coefficient count, and $N$ is the number of epochs with measurements. The common innovation covariance schedule makes the log-determinant cancel. The independent validation trajectories provide a second check through one-step innovation RMS. The test trajectories enter only after this comparison.

## 4. Estimate — fit gains by prediction error

Following Lecture 3, identify the class, criterion, and solver before reading the fit results.

| Model class | Criterion | Solver |
| --- | --- | --- |
| Phase-indexed six-state STM and three global coefficients | Sum of squared standardized one-step innovations | Bounded least squares |
| Same STM with gains interpolated between phase knots | Same data loss, with an optional cyclic smoothness penalty | Bounded linear least squares |

For Lecture 4, write the standardized innovation stack as $e(g)=e(g_0)+J(g-g_0)$. With the covariance schedule fixed, the predictor is affine in the gain coefficients even though the simulator propagates nonlinear dynamics. Inspect the singular values of $J$ to see which parameter combinations the training data constrain.

For Lecture 5, the Gaussian working model with a common fixed covariance schedule gives a negative log-likelihood equal to half the standardized squared error plus terms independent of the gains. The smoothness penalty is an added modeling choice for the periodic fit. The held-out density and ACF comparison below checks distribution shape and serial dependence separately.

Estimate each gain law from the eight training trajectories by minimizing one-step angular innovations standardized by their joint predicted covariance. This is a weighted prediction-error fit using measured angles and commanded burns. Evaluate unsmoothed candidates for selection, and retain the smoothed six-window fit as the periodic comparison for the final test and annual trial.
'''),
('code', '''
global_fit=sk.fit_greybox(orbit,data['training'])
fit=sk.fit_periodic_greybox(orbit,data['training'],
    windows=orbit.settings['periodic_gain_windows'],
    smoothing=orbit.settings['periodic_gain_smoothing'])
gains=fit['gains']
models={'Global gains':global_fit['gains'],'Periodic gains':gains}
table(['Phase [deg]','X gain','Y gain','Z gain'],
      [(f'{phase:.0f}',*(f'{value:.4f}' for value in local))
       for phase,local in zip(fit['knot_phase_deg'],fit['knot_gains'])])
print('Global gains:',global_fit['gains'])
evidence.gain_sensitivities(global_fit, fit, OUT/'figures')

def save_fit(name, result):
    values={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in result.items()}
    (OUT/name).write_text(json.dumps(values,indent=2)+'\\n')

save_fit('greybox_fit.json',fit)
save_fit('global_greybox_fit.json',global_fit)

training = data['training']
window_counts = sorted({3, fit['windows']})
n_epochs = int(training.visible.any(axis=-1).sum())
candidates = [('Global',3,global_fit['cost'],global_fit['gains'])]
for windows in window_counts:
    candidate = sk.fit_periodic_greybox(orbit, training, windows=windows, smoothing=0)
    candidates.append((f'{windows} phase windows',3*windows,
                       candidate['training_cost'],candidate['gains']))
selection = []
for name, d, cost, candidate_gains in candidates:
    validation = sk.predict(orbit, data['validation'], candidate_gains)['standardized']
    selection.append(dict(model=name, d=d, training_sum_squares=2*cost,
                          bic_relative=2*cost+d*np.log(n_epochs),
                          validation_rms=float(np.sqrt(np.nanmean(validation**2)))))
best = min(selection,key=lambda r:r['bic_relative'])
table(['Training candidate','Gain coefficients','Training sum of squares','ΔBIC','Validation RMS [standardized]'],
      [(r['model'],r['d'],f"{r['training_sum_squares']:.1f}",
        f"{r['bic_relative']-best['bic_relative']:.2f}",f"{r['validation_rms']:.3f}") for r in selection])
best_validation = min(selection,key=lambda r:r['validation_rms'])
display(Markdown(f"**Model selection.** The lowest nominal BIC is **{best['model']}**. "
                 f"The lowest validation innovation RMS is **{best_validation['model']}**. "
                 "Lower BIC favors explaining the data with fewer gain coefficients. "
                 "The validation score checks how well those gains predict angles on new trajectories."))
(OUT/'gain_model_selection.json').write_text(json.dumps(selection,indent=2)+'\\n')
'''),
('md', r'''
## 5. Validate — independent test trajectories

Freeze the fitted candidates, then compare one-step prediction, free simulation, and residuals on the same four test trajectories.
'''),
('md', r'''
### Check one-step prediction and free simulation

Compare each model's state estimate against the simulator's truth. The free prediction uses the first angular update and the known burn commands, then coasts without more angles. The updated estimate uses angles every time an LSO is visible. The angular RMSE below is the one-step error **before** using that epoch's measurement.
'''),
('code', '''
scores={model:{split:sk.prediction_scores(orbit,rec,model_gains) for split,rec in data.items()}
        for model,model_gains in models.items()}
table(['Split','Model','Angular RMSE [arcsec]','Navigation position RMSE [km]','Navigation velocity RMSE [m/s]'],
      [(split,model,f"{q['angular_innovation_rmse_arcsec']:.3g}",
        f"{q['navigation']['position_rmse_km']:.3g}",f"{q['navigation']['velocity_rmse_m_s']:.3g}")
       for model,result in scores.items() for split,q in result.items() if split != 'training'])
(OUT/'prediction_scores.json').write_text(json.dumps(scores['Periodic gains'],indent=2)+'\\n')
(OUT/'model_comparison_scores.json').write_text(json.dumps(scores,indent=2)+'\\n')
test=data['test']
predictions={label:(sk.predict(orbit,test,local),sk.predict(orbit,test,local,free_run=True))
             for label,local in models.items()}
pred,free=predictions['Periodic gains']
plots.compare_heldout(orbit,test,predictions,OUT/'figures')
np.savez_compressed(OUT/'test_predictions.npz',**pred,free_simulation=free['navigation'])
for label, q in scores.items():
    pos = q['test']['navigation']['position_rmse_km']
    coast = q['test']['free_run']['position_rmse_km']
    display(Markdown(f"**{label}.** Test position RMSE is {pos:.3f} km with angle updates "
                     f"and {coast:.3f} km in free prediction."))
'''),
('md', r'''
### Check the burn path $G$ and noise path $H$

An **innovation** is a measured angle minus its one-step prediction. For this check, the filter standardizes the innovations jointly using its predicted covariance, including correlations among visible angles at the same epoch. These standardized coordinates can mix visible angles, so the whiteness check refers to predictor coordinates. Use the same standardized residuals in both panels. The simulated sensor injection is established in Notebook 01.

- **$G$ | Do past burns explain part of the prediction error?** Compare the CCF stems with the gray simultaneous limit. It comes from the largest pair-count-scaled CCF across all tested axes, coordinates and delays in each randomized-command draw. A crossing corresponds to a model-wide $p<0.05$ and gives evidence of a remaining burn-related error. The reference conditions on the observed residuals and visibility. Delay 1 pairs $u_k$ with the innovation at $k+1$.
- **$H$ | Do prediction errors retain serial structure?** The gray ACF band is pointwise, so isolated crossings can occur under whiteness. Use the Holm-adjusted Ljung–Box tests for the decision across all eligible trajectory–coordinate runs. A rejection flags remaining serial structure and motivates checking the predictor or its uncertainty model.
'''),
('code', '''
reports={label:ld.residual_report(updated['standardized'],test.u,orbit.settings['residual_lags'])
         for label,(updated,_) in predictions.items()}
residual=reports['Periodic gains']
evidence.residual_example(reports['Global gains'], alpha, OUT/'figures')
decisions = residual_table(reports, alpha)
diagnostic_rows = [dict(model=model, **decision) for model, decision in decisions.items()]
max_delay = diagnostic_rows[0]['max_command_lag_samples']
print(f'The CCF screen covers delays 1–{max_delay} samples. '
      'The Ljung–Box test requires at least 24 consecutive samples.')
(OUT/'gain_model_diagnostics.json').write_text(json.dumps(diagnostic_rows,indent=2)+'\\n')
np.savez_compressed(OUT/'residual_checks.npz',**{k:v for k,v in residual.items() if isinstance(v,np.ndarray)})
(OUT/'optical_residual_summary.json').write_text(json.dumps({k:v for k,v in residual.items() if not isinstance(v,np.ndarray)},indent=2)+'\\n')
'''),
('md', r'''
### Check the Gaussian working model

Use a common standard-normal reference for the known sensor noise and the covariance-standardized held-out innovations. The histogram asks whether the spread and shape match the assumed distribution. The ACF asks whether errors remain related across lags. In this coordinate, the recovered noise has a standardized SD of 0.97 and the innovation has an SD of 1.17, so the fitted predictor leaves more scatter than its predicted covariance suggests. Read the difference in spread as a covariance calibration check. Use the preceding H decision for serial dependence.
'''),
('code', '''
evidence.noise_likelihood_check(orbit, test, predictions['Global gains'][0]['standardized'],
                                orbit.settings['residual_lags'], OUT/'figures')
'''),
('md', r'''
## 6. Use the model — one-year station-keeping

Guidance uses only the LSO-derived departure estimate, with state updates at every measurement sample and planner calls at every measurement sample (about 1.5 hours). Candidate burns are checked by nonlinear propagation. The one-year run reports sampled corridor performance and the cumulative commanded Δv from the actual simulated impulses.

Both runs use the revised extended navigation filter and the same single-burn planner, which targets 30% of the corridor limits. The filter propagates the estimated state with nonlinear dynamics, recomputes its local STM and visible angle Jacobians, and accounts for impulse uncertainty. The initial departure, angle-noise seed and measurement cadence are fixed. The side-by-side plots isolate the choice of a global or periodic actuator gain fit for this simulated year.
'''),
('code', '''
trials={model:sk.stationkeeping_trial(
    orbit,model_gains, navigation='extended', seed=26960,
    duration_days=orbit.settings['annual_horizon_days'],
    planning_stride_steps=orbit.settings['annual_planning_stride_steps'],
    stop_on_departure_cutoff=False)
    for model,model_gains in models.items()}
trial=trials['Periodic gains']
comparison={model:result['summary'] for model,result in trials.items()}
(OUT/'annual_model_comparison.json').write_text(json.dumps(comparison,indent=2)+'\\n')
def annual_metric(value):
    return '—' if value is None else f'{value:.3g}'
table(['Gains with revised filter','Completed','First exit [day]','Peak position [km]',
       'Peak velocity [m/s]','Burns','Commanded Δv [m/s]'],
      [(model,'Yes' if q['completed'] else 'No',
        'No exit' if q['first_sampled_exit_day'] is None else annual_metric(q['first_sampled_exit_day']),
        annual_metric(q['maximum_position_km']),annual_metric(q['maximum_velocity_m_s']),
        q['burns'],annual_metric(q['annual_delta_v_m_s']))
       for model,q in comparison.items()])
plots.compare_annual(orbit,trials,OUT/'figures')
summary=trial['summary']
table(['Metric','Observed value'],[(k,summary[k]) for k in ('completed','requested_duration_days','last_day','planning_stride_steps','planning_margin','maximum_position_km','maximum_velocity_m_s','all_evaluated_samples_inside','first_sampled_exit_day','burns','total_commanded_delta_v_m_s','annual_delta_v_m_s','visible_epoch_fraction')])
np.savez_compressed(OUT/'closed_loop.npz',**{k:v for k,v in trial.items() if k!='summary'})
(OUT/'closed_loop_summary.json').write_text(json.dumps(summary,indent=2)+'\\n')
for model, q in comparison.items():
    exit_day = q['first_sampled_exit_day']
    if exit_day is not None:
        reading = (f'First corridor violation on day {exit_day:.2f}. '
                   'Cumulative commanded Δv includes burns after the violation.')
    elif q['completed']:
        reading = 'Every evaluated sample stayed inside both corridor limits for the full year.'
    else:
        reading = 'The run ended before the full year without an observed corridor violation.'
    display(Markdown(f'**{model}.** {reading}'))
display(Markdown('The paired comparison uses one starting departure and one observation-noise seed.'))
'''),
('md', r'''
### Conclusion and identification-loop decision

**Structure.** The phase-dependent impulse response established in Notebook 01 motivates keeping the phase-indexed dynamics in both fits. The comparison here tests whether the gain coefficients themselves need to vary with phase.

**Orders and estimate.** The three-coefficient global gain model minimizes nominal BIC. The nine- and eighteen-coefficient fits reduce the training loss, with $\Delta\mathrm{BIC}$ of 34.4 and 84.4. The best validation RMS has little separation from the three-window fit at the displayed precision. Retain the simpler gain law and compare it with the smoothed periodic fit under the same conditions.

**Validation.** On independent tests, both gains give about 0.37 km updated position RMSE. The command–innovation screens give $p=0.715$ and $0.620$ for global and periodic gains, with 0 of 24 adjusted Ljung–Box rejections for either fit. These checks support one-step prediction over the observed lags and visibility intervals. Free-propagation errors and annual corridor performance come from separate checks.

**Use and loop-back.** In the paired example, global gains stay within the sampled corridor for the year and command 6.47 m/s. The periodic-gain case exits the velocity corridor near day 91.8 and commands 6.61 m/s over the simulated year. Use the global fit as the baseline for this application. The periodic case sends the control comparison back to validation over additional starting departures and noise realizations. A detectable burn–innovation pattern would send identification back to the gain law or excitation design. Detectable serial structure would send it back to the disturbance or measurement model.
'''),
('md', r'''
## Supporting channel figures

Check what the worked residual figure shows across all eligible predictor coordinates and both gain models.
'''),
('code', '''
course.residual_checks(reports, 'heldout', alpha, OUT/'figures')
''')]



def check_snapshot(path, expected):
    """Check the committed source and that it contains a successful execution."""
    saved = nb.read(path, as_version=4)
    nb.validate(saved)
    actual_source = [(cell.cell_type, cell.source) for cell in saved.cells]
    expected_source = [(cell.cell_type, cell.source) for cell in expected.cells]
    if actual_source != expected_source:
        raise SystemExit(f'{path.name}: sources changed. Rebuild, run and commit the notebook.')
    code = [cell for cell in saved.cells if cell.cell_type == 'code']
    if any(cell.execution_count is None or any(out.output_type == 'error' for out in cell.outputs)
           for cell in code):
        raise SystemExit(f'{path.name}: commit a successful execution of every code cell.')
    if not any('image/png' in out.get('data', {}) for cell in code for out in cell.outputs):
        raise SystemExit(f'{path.name}: commit the executed notebook with inline figures.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check committed notebooks without overwriting them')
    args = parser.parse_args()
    for name, cells in [('01_stationkeeping_identification.ipynb', INTRO),
                        ('02_stm_greybox_stationkeeping.ipynb', MODEL)]:
        path = ROOT / 'notebooks' / name
        expected = notebook(cells)
        if args.check:
            check_snapshot(path, expected)
        else:
            nb.write(expected, path)
        print(name)
