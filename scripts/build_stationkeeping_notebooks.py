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
('md', r'''
### Verify the simulated sensor noise

The experiment injects independent, zero-mean noise after the line-of-sight calculation. This simulator-only comparison recovers those draws by subtracting the ideal angle at the known true state. The raw measured offset can have serial structure from the trajectory even when the additive sensor noise is white. For an observed system, whiteness of fitted innovations alone cannot identify the physical point of noise entry.
'''),
('code', '''
evidence.sensor_noise_acf(matched_angles, orbit.sigma_angle / sk.ARCSEC,
                          orbit.settings['residual_lags'], OUT/'figures')
sensor = ld.residual_report(matched_angles['Sensor noise'], training.u, orbit.settings['residual_lags'])
tests = sensor['eligible_whiteness_tests']
rejected = np.count_nonzero(sensor['ljung_box_holm_p'] < orbit.settings['alpha'])
display(Markdown(f'**Sensor noise whiteness.** Ljung–Box rejects {rejected}/{tests} eligible '
                 'runs after Holm adjustment. The experiment finds no detectable serial structure '
                 'in the recovered sensor noise at the tested lags.' if not rejected else
                 f'**Sensor noise whiteness.** {rejected}/{tests} runs reject after Holm adjustment.'))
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

Run the LSO filter with the physical state-transition and observation maps. It updates the state when angles are visible and propagates it through gaps. The measured-angle diagnostics above describe the optical experiment. The forecast study assesses stationarity of the reconstructed state inputs.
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

**Validation and use.** The simulator injects white noise at the sensor. The truth-subtracted noise comparison checks that procedure, and the unit-gain baseline leaves no detectable burn-related or serial structure in the eligible validation innovations at the tested lags. The rolling cost study uses the same navigation architecture and a global gain fit calibrated from the open-loop training arcs. The uncontrolled propagation motivates corrective burns. For a reliable single frequency-response description, return to the experiment and collect more independent excitation records over comparable phase intervals.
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
display(Markdown(f'**Phase sensitivity.** Horizon sensitivity varies by a factor of '
                 f'{response.max()/response.min():.2g}. The dominant Floquet multiplier is {radius:.3g}.'))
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
# 2. How much Δv should we budget for the next station-keeping window?

At the beginning of each day, forecast the commanded $\Delta v$ over the next **5, 10, or 15 days**. The guidance policy maintains a sampled corridor of **10 km** position and **0.1 m/s** velocity departure when successful. Annual $\Delta v$ is a separate reporting quantity. Accumulate forecasts over disjoint windows to build the one-year rolling backtest.

## 1. Experiment — observe the guidance policy

Use the latest available post-update LSO navigation state at or before each integer-day forecast origin. Simulations start with independent draws of initial departure and sensor noise. All runs use the same extended LSO filter, the same single-burn planner, and global gains fitted on the independent open-loop optical training arcs. Record actual burn costs and sampled corridor violations. Keep entire rollouts in one split.
'''),
('code', SETUP+'''
from halo_tracking import cost_forecast as cf
from halo_tracking import cost_report as cr
orbit, optical = sk.restore_study(ROOT, OUT/'data')
gains = sk.fit_greybox(orbit, optical['training'])['gains']
records = cf.generate_rollouts(ROOT, gains, OUT/'cost_rollouts')
cr.forecast_diagram(OUT/'figures')
table(['Split','Independent rollouts','Days per rollout','Seed range'],
      [(split, len(group), f"{float(group[0]['duration']):g}",
        f"{int(group[0]['seed'])}–{int(group[-1]['seed'])}") for split, group in records.items()])
'''),
('md', r'''
### Check stationarity for every candidate feature

The plots show each feature's mean and standard deviation across independent training rollouts. The band shows spread across rollouts. Test stochastic features one rollout at a time, using ADF for the unit-root null and KPSS for the level-stationarity null. A KPSS rejection is evidence against level stationarity for the named feature in that rollout. The sine and cosine of phase are deterministic by construction, so their periodicity is shown directly.
'''),
('code', '''
rows = cr.feature_moments(records['training'], OUT/'figures')
table(['Feature','ADF rejections','KPSS rejections','Reading at 5%'], rows)
cr.spectral_screen(records['training'], OUT/'figures')
'''),
('md', r'''
## 2. Structure — predict the cost of a fixed horizon

The output is $\sum\|\Delta\mathbf v_k\|$ for burns in the half-open window $[t,t+H)$. It is the cost that this fixed guidance policy incurs, including costs in windows where the policy fails the corridor. Record failures separately. The predictors use signed position and velocity departures, position and velocity uncertainty $\sqrt{\mathrm{tr}(P_{\rm pos})}$ and $\sqrt{\mathrm{tr}(P_{\rm vel})}$, and sine and cosine of phase. The uncertainty summaries retain the marginal spread. Cross-covariance entries are outside this candidate feature set.

## 3. Orders — compare current-state and history models

Compare a constant budget, departure alone, departure plus phase, all current features, and all current features plus executed burn cost over the preceding five days. Early forecasts use the history available since rollout start. That extra feature tests one form of memory. The forecast horizon controls how far forward we predict, and the daily update cadence controls when forecasts are issued.

## 4. Estimate — select on training and validation rollouts

Fit least squares on nonoverlapping training windows. Use nominal Gaussian BIC to compare orders **within each horizon**. Consecutive windows in one rollout can still be dependent, so use BIC as a complexity diagnostic. Compare validation MAE relative to the corresponding constant budget on common forecast dates. Treat scores within one percentage point of the best baseline-relative MAE as comparable. Within that tolerance, prefer a shorter horizon and then lower BIC. Estimate the 90% forecast interval from the validation errors. Nonnegative forecasts enforce the physical cost bound.
'''),
('code', '''
selected, candidates = cf.compare_models(records)
table(['Horizon [days]', 'Model', 'ΔBIC within horizon', 'Validation MAE [m/s]', 'MAE / constant'],
      [(q['horizon'], q['name'], f"{q['delta_bic']:.1f}", f"{q['validation_mae']:.4f}",
        f"{q['relative_mae']:.2f}") for q in candidates])
history = [q for q in candidates if q['name'] == 'Current + burn history']
current = [q for q in candidates if q['name'] == 'Current inputs']
chosen_now = next(q for q in current if q['horizon'] == selected['horizon'])
chosen_history = next(q for q in history if q['horizon'] == selected['horizon'])
history_change = chosen_now['validation_mae']-chosen_history['validation_mae']
display(Markdown(f"**Selection.** Use {selected['name'].lower()} for {selected['horizon']} days. "
                 f"Its validation MAE is {selected['relative_mae']:.1%} of the constant budget's. "
                 f"Adding five-day burn history changes MAE at this horizon by "
                 f"{-history_change:+.5f} m/s (history model minus current-input model)."))
'''),
('md', r'''
## 5. Validate — test on unseen one-year rollouts

Use the selected model and its same-horizon constant benchmark. Check causal input–output correlation against realized future cost and input–residual correlation against forecast error. Positive lead means the feature occurs earlier. Overlapping daily windows and orbital phase can induce correlations, so treat the CCF peaks as descriptive. Compare the frozen models for all three horizons again on common test dates. Report the chosen model on all its eligible test windows in the scatter plot. The sensor-whiteness test belongs to Notebook 01.
'''),
('code', '''
test = cf.test_forecasts(selected, records['test'])
baseline = next(q for q in candidates if q['name'] == 'Constant budget' and q['horizon'] == selected['horizon'])
reference = cf.test_forecasts(baseline, records['test'])
horizon_scores = cf.compare_test_horizons(candidates, records['test'])
table(['Horizon [days]', 'Frozen model', 'Test MAE [m/s]', 'Constant MAE [m/s]', 'Interval coverage'],
      [(h, name, f'{mae:.3f}', f'{constant:.3f}', f'{coverage:.0%}')
       for h, name, mae, constant, coverage in horizon_scores])
ccf_rows = cr.causal_ccfs(records['training'], test, selected['horizon'], OUT/'figures')
table(['Feature', 'Peak cost lead [day]', 'Cost CCF', 'Peak error lead [day]', 'Error CCF'], ccf_rows)
cr.forecast_validation(test, reference, OUT/'figures')
'''),
('md', r'''
## 6. Use the model — accumulate a one-year budget

Issue the displayed budget forecasts at disjoint window starts. At each start use the latest available information, then add only that window's forecast. Fit a direct model for the final partial window using the same feature set. The cumulative forecast is a rolling backtest with information updates throughout the year. Corridor outcomes refer to the simulated guidance policy.
'''),
('code', '''
years = cf.annual_backtest(selected, records['training'], records['test'])
table(['Held-out seed','Realized annual Δv [m/s]','Rolling annual Δv [m/s]','Corridor outcome'],
      cr.annual_cost(years, OUT/'figures'))
annual = dict(horizon=int(selected['horizon']), model=selected['name'],
              final_window=float(years[0]['final_window']),
              rollouts=[dict(seed=q['seed'], edges=q['days'].tolist(), realized=q['actual'].tolist(),
                             forecast=q['predicted'].tolist(),
                             first_exit=None if q['first_exit'] is None else float(q['first_exit']))
                        for q in years])
(OUT/'rolling_cost_summary.json').write_text(json.dumps(annual, indent=2)+'\\n')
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
