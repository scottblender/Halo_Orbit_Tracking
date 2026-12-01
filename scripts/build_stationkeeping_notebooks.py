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


COMMON = r'''
from pathlib import Path
import json
import numpy as np
from IPython.display import display, Markdown
from halo_tracking import lso_stationkeeping as sk
from halo_tracking import cost_forecast as cf
from halo_tracking import cost_report as cr
ROOT = Path.cwd()
if not (ROOT/'configs').exists():
    ROOT = ROOT.parent
OUT = ROOT/'artifacts'/'stationkeeping'
OUT.mkdir(parents=True, exist_ok=True)

def table(headers, rows):
    display(Markdown('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+
                     '\n'.join('| '+' | '.join(map(str, row))+' |' for row in rows)))
'''

OPTICAL_DATA = r'''
orbit, optical = sk.restore_study(ROOT, OUT/'data')
'''

GENERATE_ROLLOUTS = r'''
gains = sk.fit_greybox(orbit, optical['training'])['gains']
records = cf.generate_rollouts(ROOT, gains, OUT/'cost_rollouts')

'''

ROLLOUTS = OPTICAL_DATA.rstrip()+'\n'+GENERATE_ROLLOUTS.lstrip()

INTRO = [
("md", r'''
# 1. Identify a rolling station-keeping cost forecast

**Research question.** Given the estimated departure from a nominal near-rectilinear halo orbit (NRHO), navigation uncertainty, and orbital phase, how much commanded $\Delta v$ should we budget over the next several days?

## Background — why does this orbit need station-keeping?

**Purpose.** Check whether the spacecraft stays within the required position and velocity corridor without burns.

**Reason.** The trajectory locates the reference orbit and lunar surface observatories. An uncontrolled propagation shows how a small initial departure grows, and the one-orbit state transition tests whether small perturbations can grow from orbit to orbit.
'''),

("code", COMMON.strip()+'\n\n'+ r'''
from halo_tracking import lso_report_plots as plots
import matplotlib.pyplot as plt

orbit = sk.OrbitModel(*sk.physics.load_settings(ROOT))
no_day, no_y, no_summary = sk.uncontrolled(orbit)
with plt.rc_context(cr.FIGURE_STYLE):
    plots.geometry_growth(orbit, no_day, no_y, no_summary, OUT/'figures', show_caption=False)
one_orbit = np.eye(6)
for transition in orbit.A:
    one_orbit = transition @ one_orbit
radius = np.max(np.abs(np.linalg.eigvals(one_orbit)))
table(['Largest one-orbit multiplier'], [(f'{radius:.2f}',)])
'''.strip()),
("md", r'''
**Answer.** The uncontrolled trajectory crosses both corridor limits. The largest one-orbit multiplier exceeds 1, so the reference orbit is locally unstable.

## 1. Experiment — what do the telescopes observe?

Each simulated lunar telescope records **right ascension** and **declination**, two angles that locate the spacecraft on its sky. The first figure shows raw measurements over three nominal orbital periods from a simulation run for visualization. Each dot is one recorded angle. The visibility gate beneath the angles shows whether the spacecraft met that telescope's viewing criteria at each sample. When the gate is blocked, the angle plots have a gap. Dashed lines mark the nominal orbit boundaries, so you can compare the angle patterns and visibility gaps across cycles.

Declination and visibility patterns recur near the same orbital phase. Right ascension is measured in inertial coordinates and can shift from one orbit to the next as the viewing geometry rotates.

The second figure shows the mean and sample variance at each observation time across the three-orbit visualization runs. The variance shows how much the measured angles differ across runs, including both trajectory differences and sensor noise, so its pattern can change across cycles. Each variance point requires at least two visible runs. The right-ascension statistics account for angle wrap. Model fitting and validation use the original experiment splits.
'''),
("code", OPTICAL_DATA.strip()+'\n\n'+r'''
from halo_tracking.lso_course_plots import raw_angle_overview

angle_display = sk.make_experiment(orbit, count=len(optical['training'].seeds),
                                   first_seed=36000, periods=3)
raw_angle_overview(orbit, angle_display, OUT/'figures')
'''.strip()),
("md", r'''
### Which measurements become forecast inputs?

**Purpose.** Define what the model knows at each forecast date and what it predicts.

**Reason.** The block diagram traces LSO angles through navigation to the forecast and guidance planner. Keep whole trajectories in one split so model selection and testing use independent runs.

The **forecast horizon** is the forward budget window. We compare 5, 10, and 15 days with daily forecast updates and one fixed guidance policy.
'''),
("code", GENERATE_ROLLOUTS.strip()+'\n\n'+ r'''
cr.forecast_diagram(OUT/'figures')
table(['Split','Independent rollouts','Days per rollout','Seed range'],
      [(split, len(group), f"{float(group[0]['duration']):g}",
        f"{int(group[0]['seed'])}–{int(group[-1]['seed'])}") for split, group in records.items()])
'''.strip()),
("md", r'''
**Answer.** Each forecast uses the latest position and velocity departure estimates, covariance-derived uncertainty, and orbital phase. It predicts the sum of commanded $\Delta v$ magnitudes in the forward window.

### Does the injected sensor noise behave as white noise?

**Purpose.** Verify the temporal whiteness of the simulated LSO angle errors. White sensor noise is the run’s only injected random disturbance.

**Reason.** Subtracting the ideal angle at the true simulated position isolates the injected error. The ACF gray bands screen individual lags. Holm-adjusted Ljung–Box tests assess serial dependence across lags within each eligible record.
'''),
("code", r'''
from halo_tracking import lso_diagnostics as ld
from halo_tracking import lso_evidence as evidence
training = optical['training']
noise = training.angles - evidence.ideal_angles_at_truth(orbit, training)
noise[..., 0] = sk.wrap(noise[..., 0])
noise = noise.reshape(*noise.shape[:2], -1)/sk.ARCSEC
sensor = ld.residual_report(noise, training.u, orbit.settings['residual_lags'])
alpha = orbit.settings['alpha']
rejected, eligible = cr.sensor_noise_acf(sensor, orbit.dt_s/3600, alpha, OUT/'figures')
table(['Significance level', 'Eligible records', 'Ljung–Box rejections'],
      [(f'{alpha:.0%}', eligible, rejected)])
'''),
("md", r'''
**Answer.** None of the eligible sensor records showed detectable serial dependence at the tested lags. The recovered sensor noise is consistent with temporal whiteness.
'''),
("md", r'''
### Is the forecast data stationary?

**Purpose.** Determine whether a single wide-sense stationarity assumption fits the forecast inputs.

**Reason.** The mean and ±1 SD band show how the training ensemble changes over elapsed time. The Studio 06 plots show four consecutive segments for each rollout. Each point is the difference from that rollout’s average segment statistic, divided by the reference-band half-width. A red ring marks a crossing of the gray ±1 band. One or more crossings count as one flagged rollout in the table. Phase is shown in raw units because its cycle is deterministic. The ACF shows which lags retain dependence.

ADF rejection is evidence against a unit root. KPSS rejection is evidence against level stationarity. Joint support requires ADF rejection and KPSS nonrejection on the same rollout. The phase terms follow a deterministic cycle.
'''),
("code", r'''
rows = cr.feature_moments(records['training'], OUT/'figures')
table(['Forecast feature','ADF conclusion','KPSS conclusion','Joint reading',
       'Mean flag','Variance flag'], rows)
cr.feature_segment_moments(records['training'], OUT/'figures')
rho = cr.feature_acfs(records['training'], OUT/'figures')
table(['Five-day ACF', 'Position uncertainty', 'Velocity uncertainty'],
      [('Training rollouts', f'{rho[4, 6]:.2f}', f'{rho[4, 7]:.2f}')])
'''),
("md", r'''
**Answer.** A single stationarity assumption is unsupported. Both uncertainty features flag changing variance in all five training rollouts. The phase terms cycle deterministically.
'''),
("md", r'''
### Which inputs explain the burn-cost signal?

**Purpose.** Identify frequencies where individual inputs track executed daily burn cost.

**Reason.** Welch PSD locates the cost peaks. Coherence measures linear association at those same frequencies. FRF gain and phase are displayed where coherence reaches 0.8, a descriptive cutoff.
'''),
("code", r'''
cr.spectral_screen(records['training'], OUT/'figures')
'''),
("md", r'''
**Answer.** The dominant daily burn-cost peak is near **0.125 cycles/day**, or one cycle every eight days. Orbital phase and both uncertainty features have high coherence near that peak. None of the six departure components reaches the 0.8 screen. Recent burn cost shares many frequencies with the output because it comes from the same command sequence. Read these results as closed-loop associations under the tested guidance policy.
'''),
("md", r'''
## 2. Structure — what goes into the budget forecast?

**Purpose.** Define the calculation that turns the current navigation estimate into a budget.

**Reason.** A spacecraft that is off the reference orbit may need a correction. Where it is in the orbit affects how that departure evolves. The regression uses uncertainty in the position and velocity estimates along with the departure and phase.

**Answer.** The model predicts one number, the total burn magnitude in the next window. For example, two burns of 0.02 and 0.03 m/s give a budget of 0.05 m/s. That total can also come from one 0.05 m/s burn, so it cannot identify the burn sequence.
'''),
("md", r'''
## 3. Orders — does recent burn cost add useful information?

**Purpose.** Decide which forecast inputs deserve a fitted coefficient.

**Reason.** Start with a constant budget and add the departure, phase, and uncertainty terms in stages. In this regression, order means how many terms are fitted. The two largest candidates use the same current inputs. The larger candidate adds one term for the total Δv commanded over the previous five days.

**Answer.** Compare these two candidates on the same validation windows. Their difference measures the predictive value of that one history term. Step 4 makes the selection.
'''),
("md", r'''
## 4. Estimate — which forecast horizon and feature set are supported?

**Purpose.** Select a forecast horizon and feature set before scoring the held-out years.

**Reason.** Fit least squares on disjoint training windows. BIC compares feature sets at a fixed horizon. Relative validation MAE compares horizons on common dates. Scores within one percentage point of the best are comparable, favoring the shorter horizon and then lower BIC. Validation errors calibrate the nominal 90% interval.
'''),
("code", r'''
selected, candidates = cf.compare_models(records)
lag_choices = [cf.preferred_order([q for q in candidates if q['horizon'] == lag])
               for lag in cf.HORIZONS]
table(['Forecast horizon [days]', 'Preferred model', 'Validation MAE [m/s]', 'MAE / constant'],
      [(q['horizon'], q['name'], f"{q['validation_mae']:.4f}", f"{q['relative_mae']:.1%}")
       for q in lag_choices])
at_selected_lag = [q for q in candidates if q['horizon'] == selected['horizon']]
table(['Model', 'Coefficients incl. intercept', 'ΔBIC', 'Validation MAE [m/s]'],
      [(q['name'], len(q['beta']), f"{q['delta_bic']:.1f}", f"{q['validation_mae']:.4f}")
       for q in at_selected_lag])
chosen_now = next(q for q in at_selected_lag if q['name'] == 'Current inputs')
chosen_history = next(q for q in at_selected_lag if q['name'] == 'Current + burn history')
table(['Validation MAE change with burn history [m/s]'],
      [(f"{chosen_history['validation_mae']-chosen_now['validation_mae']:+.5f}",)])
display(Markdown(
    f"**Selected model.** {selected['name']} at a {selected['horizon']}-day horizon. "
    f"Its validation MAE is {selected['relative_mae']:.1%} of the constant budget’s."
))
'''),
("md", r'''
**Answer.** The validation table shows how the selected model compares with the constant budget. The burn-history row gives the change in validation MAE from adding that one feature.
''')
]


MODEL = [
("md", r'''
# 2. Validate the forecast and check the full-year corridor

Continue the identification loop from Notebook 01. Score the forecast selected on validation data over unseen simulated years under the same guidance policy.
'''),
("code", COMMON.strip()+'\n\n'+ROLLOUTS.strip()+'\n\n'+ r'''
selected, candidates = cf.compare_models(records)

'''.strip()),
("md", r'''
## 5. Validate — how accurate is the budget forecast?

**Purpose.** Check whether the frozen forecast beats a constant budget on unseen trajectories.

**Reason.** Compare mean absolute error (MAE) on common dates. The scatter plot uses those same dates. The burn total is the sum of commanded velocity-change magnitudes in the forecast window.
'''),
("code", r'''
test = cf.test_forecasts(selected, records['test'])
horizon = selected['horizon']
horizon_scores = cf.compare_test_horizons(selected, candidates, records['test'])
table(['Forecast horizon [days]', 'Frozen model', 'Test MAE [m/s]', 'Constant MAE [m/s]', 'Interval coverage'],
      [(h, name, f'{mae:.3f}', f'{constant:.3f}', f'{coverage:.0%}')
       for h, name, mae, constant, coverage in horizon_scores])
cr.forecast_validation(test, cf.last_common_origin(records['test']), horizon, OUT/'figures')
_, _, mae, baseline_mae, _ = next(row for row in horizon_scores if row[0] == horizon)
display(Markdown(
    f"**Answer.** At the {horizon}-day horizon, held-out MAE is **{mae:.3f} m/s** "
    f"with the selected model and **{baseline_mae:.3f} m/s** with a constant budget."
))
'''),
("md", r'''
### Δv regression — do the inputs still track forecast errors?

**Purpose.** See whether forecast errors still track the inputs. The model inputs include estimated position and velocity deviations from the planned orbit, uncertainty in those estimates, and orbital phase (where the spacecraft is around the orbit). Candidate-only features are labeled.

**Reason.** Each stem is a cross-correlation (CCF) between a feature and the observed burn total or the forecast error on the same held-out windows. At one day of lead, the feature was measured one day before the forecast window began. The daily windows overlap, so the peaks are descriptive.

**Forecast error** is the actual burn total minus the forecast. A total of 0.08 m/s and a forecast of 0.05 m/s gives an error of +0.03 m/s. Positive errors mean the forecast was too low.
'''),
("code", r'''
ccf_rows = cr.budget_ccfs(test, selected, OUT/'figures')
table(['Feature', 'Peak cost lead [days]', 'Cost CCF', 'Peak error lead [days]', 'Error CCF'],
      [(name, cost_lead, f'{cost:.2f}', error_lead, f'{error:.2f}')
       for name, cost_lead, cost, error_lead, error in ccf_rows])
if ccf_rows:
    cost_peak = max(ccf_rows, key=lambda row: abs(row[2]))
    error_peak = max(ccf_rows, key=lambda row: abs(row[4]))
    display(Markdown(
        f"**Answer.** The strongest observed cost correlation is **{cost_peak[2]:+.2f}** "
        f"for {cost_peak[0]} at {cost_peak[1]} days of lead. "
        f"The strongest forecast error correlation is **{error_peak[4]:+.2f}** "
        f"for {error_peak[0]} at {error_peak[3]} days of lead."
    ))
'''),
("md", r'''
### Δv regression — do errors carry over between windows?

**Purpose.** Check for serial correlation in held-out budget forecast errors.

**Reason.** Ljung–Box tests the errors on nonoverlapping forecast windows within each independent rollout. Each rollout spans one simulated year. The budget regression predicts a total over the chosen horizon and has no fitted noise model $H$. This whiteness check uses the Δv errors from the model fitted to departure, uncertainty, and phase.
'''),
("code", r'''
rejected, eligible = cr.budget_error_whiteness(test, selected['horizon'])
display(Markdown(
    f"**Answer.** The adjusted Ljung–Box test detects serial correlation at the 5% level "
    f"in **{rejected} of {eligible}** eligible held-out simulations."
))
'''),
("md", r'''
### Telescope angle predictor — do the G and H checks pass?

| Quantity | One-step telescope-angle predictor | Five-day burn-budget forecast |
| --- | --- | --- |
| Known information | Previous position and velocity estimate, known burn command, and the orbit phase and telescope geometry at the measurement time | Current estimated position and velocity deviations from the planned orbit, their uncertainty, and orbital phase |
| Prediction | The next right ascension and declination measured by each telescope | Total commanded velocity change over the next five days |
| Role of uncertainty | The predicted covariance describes the uncertainty in the angle prediction together with the sensor noise model. It sets the scale for the error and the weight given to measurements in the state update. | Position and velocity uncertainty enter directly as regression features. |
| Error checked | Measured angle minus predicted angle, standardized by its predicted uncertainty | Actual burn total minus forecast burn total |

**How the two models connect.** The navigation filter uses telescope measurements to update the spacecraft’s estimated position, velocity, and uncertainty. The budget regression uses these quantities from navigation. The optical validation below uses separate test trajectories with randomized burn commands. It checks the one-step angle predictor used to calibrate the actuator gains.

**How to read the plots.** Each telescope has two measured angles, one per row. On the right, the $G$ check looks for angle errors that still track earlier burn commands after accounting for the estimated state. It screens all burn axes, angles, and delays together. On the left, the $H$ check looks for angle errors that track their own past. Rings mark individual band crossings. The adjusted Ljung–Box test evaluates serial dependence across lags and adjusts across eligible records for all telescopes. One sample is the time between adjacent prediction epochs.
'''),
("code", r'''
from halo_tracking import lso_diagnostics as ld
from halo_tracking import lso_evidence as evidence

optical_test = optical['test']
innovations = sk.predict(orbit, optical_test, gains)['standardized']
report = ld.residual_report(innovations, optical_test.u, orbit.settings['residual_lags'])
alpha = orbit.settings['alpha']
rows = evidence.residual_by_telescope(report, alpha, OUT/'figures')
table(['Lunar telescope', 'G: burn–error crossings', 'H: pointwise error crossings',
       'H: adjusted Ljung–Box rejections'],
      [(site, g, h, f'{rejected}/{eligible}') for site, g, h, rejected, eligible in rows])
p_value = report['ccf_global_p']
g_text = f'{p_value:.3g}' if p_value is not None else 'unavailable'
rejected = sum(row[3] for row in rows)
eligible = sum(row[4] for row in rows)
display(Markdown(
    f"**Answer.** Across all telescopes, the burn–angle error test gives **p = {g_text}**. "
    f"The adjusted angle error autocorrelation tests reject **{rejected} of {eligible}** "
    f"eligible records at the {alpha:.0%} level. "
    f"One prediction sample is **{orbit.dt_s / 3600:.2f} hours**."
))
'''),
("md", r'''
## 6. Use the model — does station-keeping hold the corridor, and what is the annual cost?

**Purpose.** Verify the sampled corridor and compare annual realized and forecast $\Delta v$.

**Reason.** Compare each day’s peak departures with the 10 km and 0.1 m/s limits. Sum costs over disjoint windows so each burn contributes once.
'''),
("code", r'''
years = cf.annual_backtest(selected, records['training'], records['test'])
limits = [orbit.settings['position_limit_km'], orbit.settings['velocity_limit_m_s']]
table(['Seed', 'Actual annual burn total [m/s]', 'Forecast annual burn total [m/s]',
       'Peak position deviation [km]', 'Peak velocity deviation [m/s]', 'Within limits'],
      cr.annual_cost(years, records['test'], limits, OUT/'figures'))
by_seed = {int(r['seed']): r for r in records['test']}
annual = dict(horizon=int(selected['horizon']), model=selected['name'], corridor_limits=limits,
              final_window=float(years[0]['final_window']), rollouts=[
    dict(seed=q['seed'], edges=q['days'].tolist(), realized=q['actual'].tolist(),
         forecast=q['predicted'].tolist(), first_exit=None if q['first_exit'] is None else float(q['first_exit']),
         corridor_edges=by_seed[q['seed']]['corridor_edges'].tolist(),
         corridor_peaks=by_seed[q['seed']]['corridor_peaks'].tolist())
    for q in years])
(OUT/'rolling_cost_summary.json').write_text(json.dumps(annual, indent=2)+'\n')
inside = sum(q['first_exit'] is None for q in years)
year_mae = np.mean([abs(q['actual'][-1]-q['predicted'][-1]) for q in years])
table(['Years inside the sampled corridor', 'Annual Δv MAE [m/s]'],
      [(f'{inside} of {len(years)}', f'{year_mae:.3f}')])
peak_velocity_deviation = max(r['corridor_peaks'][:, 1].max() for r in records['test'])
display(Markdown(
    f"**Answer.** **{inside} of {len(years)}** test years stayed inside the sampled limits. "
    f"The annual budget MAE was **{year_mae:.3f} m/s**. The largest sampled velocity "
    f"deviation was **{peak_velocity_deviation:.4f} m/s** against a **{limits[1]:.4f} m/s** limit."
))
'''),
("md", r'''
## What can we conclude about the system?

**Purpose.** Bring together the findings that determine how the forecast can be used.

**Reason.** Orbit dynamics, measurement noise, and forecast errors describe different parts of the system.

**Answer.** The current-input model supports five-day cost forecasting under the tested policy. The evidence and limits are summarized below.

| Question | Conclusion and evidence |
| --- | --- |
| Linearity and time invariance | The physical orbit dynamics are nonlinear and the local response varies periodically with phase. The linearization changes along the reference trajectory in Notebook 01. |
| Stability | The open-loop NRHO is locally unstable. The largest one-orbit multiplier is 3.05. With station-keeping active, all three test years stay inside the sampled corridor. |
| Stationarity | The features do not jointly support wide-sense stationarity. Both uncertainty features show changing segment variance in every training rollout. The phase terms cycle deterministically. |
| Input–output explanation | Phase and uncertainty share the dominant burn-cost frequency. The current inputs improve five-day MAE by about 40% against the constant budget. Budget errors retain serial dependence. |
| Invertibility | The scalar total cannot uniquely recover the input state or burn sequence. |
| Forecast horizon and features | Validation selects the horizon and features. Forecasts update daily under the tested guidance policy. |
| Sensor noise | White LSO sensor noise is the only injected random disturbance during the station-keeping run. Its temporal whiteness check passes. |
| Optical predictor G and H | No detectable burn–innovation association or serial correlation in standardized innovations at the tested lags. |
| Δv regression errors | The held-out cross-correlations screen for patterns involving individual features. The nonoverlapping-window tests check whether errors persist over time. |
''')
]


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
