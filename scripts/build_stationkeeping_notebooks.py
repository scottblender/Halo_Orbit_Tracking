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

ROLLOUTS = r'''
orbit, optical = sk.restore_study(ROOT, OUT/'data')
gains = sk.fit_greybox(orbit, optical['training'])['gains']
records = cf.generate_rollouts(ROOT, gains, OUT/'cost_rollouts')

'''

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

## 1. Experiment — what are the inputs and output?

**Purpose.** Define what the model knows at each forecast date and what it predicts.

**Reason.** The block diagram traces LSO angles through navigation to the forecast and guidance planner. Keep whole trajectories in one split so model selection and testing use independent runs.

The **operational system lag** is the forward budget window. We compare 5, 10, and 15 days with daily forecast updates and one fixed guidance policy.
'''),
("code", ROLLOUTS.strip()+'\n\n'+ r'''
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
## 4. Estimate — which operational lag and feature set are supported?

**Purpose.** Select an operational lag and regression order before scoring the held-out years.

**Reason.** Fit least squares on disjoint training windows. BIC compares feature sets for a common lag. Relative validation MAE compares lags on common dates. Scores within one percentage point of the best are comparable, favoring shorter lag and then lower BIC. Validation errors calibrate the nominal 90% interval.
'''),
("code", r'''
selected, candidates = cf.compare_models(records)
lag_choices = [cf.preferred_order([q for q in candidates if q['horizon'] == lag])
               for lag in cf.HORIZONS]
table(['Operational system lag [days]', 'Preferred model', 'Validation MAE [m/s]', 'MAE / constant'],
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
'''),
("md", r'''
**Answer.** Use current departure, uncertainty, and phase at a **5-day operational lag**. Its validation MAE is **57.7%** of the constant budget’s. The five-day burn-history term adds negligible improvement.
''')
]


MODEL = [
("md", r'''
# 2. Validate the forecast and check the full-year corridor

Continue the identification loop from Notebook 01. Score the frozen five-day, current-input forecast over three unseen simulated years under the same guidance policy.
'''),
("code", COMMON.strip()+'\n\n'+ROLLOUTS.strip()+'\n\n'+ r'''
selected, candidates = cf.compare_models(records)

'''.strip()),
("md", r'''
## 5. Validate — how accurate is the five-day forecast?

**Purpose.** Check whether the frozen forecast beats a constant budget on unseen trajectories.

**Reason.** Compare mean absolute error (MAE) on common dates. In the scatter plot, points near the diagonal have small errors.
'''),
("code", r'''
test = cf.test_forecasts(selected, records['test'])
horizon_scores = cf.compare_test_horizons(candidates, records['test'])
table(['Operational system lag [days]', 'Frozen model', 'Test MAE [m/s]', 'Constant MAE [m/s]', 'Interval coverage'],
      [(h, name, f'{mae:.3f}', f'{constant:.3f}', f'{coverage:.0%}')
       for h, name, mae, constant, coverage in horizon_scores])
cr.forecast_validation(test, OUT/'figures')
'''),
("md", r'''
**Answer.** On common dates the five-day forecast reduces held-out MAE from **0.051 to 0.031 m/s**, about **40%**. The forecast is useful for budgeting under the tested guidance policy.
'''),
("md", r'''
### Δv regression — do the inputs still track forecast errors?

**Purpose.** Use the G-style input–residual CCF to assess the fitted relationship between future Δv and the forecast features: estimated position and velocity departure, navigation uncertainty, and orbital phase. The history candidate is included in the CCF as a diagnostic.

**Reason.** The input–cost CCF shows the original associations. The input–residual CCF shows what remains after fitting. Positive lead places the input first. The daily targets overlap, so the CCF peaks are descriptive.
'''),
("code", r'''
ccf_rows = cr.causal_ccfs(records['training'], test, selected['horizon'], OUT/'figures')
table(['Feature', 'Peak cost lead [day]', 'Cost CCF', 'Peak error lead [day]', 'Error CCF'], ccf_rows)
'''),
("md", r'''
**Answer.** The strongest input–cost association is for sine of phase, with peak magnitude **0.77**. Velocity uncertainty has the largest remaining input–residual peak, **0.26**. That flags a possible gap in the Δv regression. These CCFs leave formal significance open.
'''),
("md", r'''
### Δv regression — do errors carry over between windows?

**Purpose.** Check for serial correlation in held-out five-day budget forecast errors.

**Reason.** Ljung–Box tests the errors on nonoverlapping five-day windows within each independent rollout. Each rollout spans one simulated year. The budget regression predicts a five-day total and has no fitted noise model $H$. This whiteness check uses the Δv errors from the model fitted to departure, uncertainty, and phase.
'''),
("code", r'''
rejected, eligible = cr.budget_error_whiteness(test, selected['horizon'])
print(f'Adjusted Ljung–Box at 5%: {rejected} of {eligible} independent rollouts rejected.')
'''),
("md", r'''
**Answer.** Rollouts **1 and 3** show serial correlation in the five-day budget errors. Rollout 2 gives insufficient evidence of serial correlation. The result describes the budget forecast.
'''),
("md", r'''
### LSO angle predictor — do the G and H checks pass?

**Purpose.** Validate the periodic-STM angle predictor used to fit the actuator gains.

**Reason.** Use independent optical test trajectories with randomly commanded burns. The residual is the observed LSO angle minus its one-step prediction, standardized by the predicted innovation covariance. Check $G$ with the burn–innovation CCF. The global CCF p-value accounts for the scan over command axes, angle channels, and lags. Check $H$ with the innovation ACF using Holm-adjusted Ljung–Box tests on eligible contiguous records. These tests apply to the calibration predictor. The long-horizon controller uses extended navigation. The figure uses LSO 1 declination as a worked example. The table summarizes the checks across the measured channels.
'''),
("code", r'''
from halo_tracking import lso_diagnostics as ld
from halo_tracking import lso_evidence as evidence

optical_test = optical['test']
innovations = sk.predict(orbit, optical_test, gains)['standardized']
report = ld.residual_report(innovations, optical_test.u, orbit.settings['residual_lags'])
alpha = orbit.settings['alpha']
evidence.residual_example(report, alpha, OUT/'figures', show_caption=False)
acf_limit, ccf_limit = ld.correlation_bounds(report, alpha)
ccf_crossings = np.count_nonzero(np.abs(report['ccf']) > ccf_limit)
acf_crossings = np.count_nonzero(np.abs(report['acf']) > acf_limit)
p_value = report['ccf_global_p']
g_text = f'{p_value:.3g}' if p_value is not None else 'Unavailable'
rejected = np.count_nonzero(report['ljung_box_holm_p'] < alpha)
eligible = report['eligible_whiteness_tests']
table(['G: CCF crossings', 'G: global CCF p', 'H: pointwise ACF crossings',
       'H: adjusted Ljung–Box rejections'],
      [(ccf_crossings, g_text, acf_crossings, f'{rejected}/{eligible}')])
'''),
("md", r'''
**Answer.** For the optical predictor, the $G$ screen finds no detectable burn–innovation correlation (**p = 0.715**). The $H$ check finds **0 of 24** eligible records with significant serial dependence after adjustment, despite three pointwise ACF crossings. This supports the one-step innovation model at the tested lags. The separate sensor check in Notebook 01 concerns the injected LSO noise itself.
'''),
("md", r'''
## 6. Use the model — does station-keeping hold the corridor, and what is the annual cost?

**Purpose.** Verify the sampled corridor and compare annual realized and forecast $\Delta v$.

**Reason.** Compare each day’s peak departures with the 10 km and 0.1 m/s limits. Sum costs over disjoint windows so each burn contributes once.
'''),
("code", r'''
years = cf.annual_backtest(selected, records['training'], records['test'])
limits = [orbit.settings['position_limit_km'], orbit.settings['velocity_limit_m_s']]
table(['Seed','Actual annual Δv [m/s]','Forecast annual Δv [m/s]',
       'Peak position [km]','Peak velocity [m/s]','Sampled corridor'],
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
'''),
("md", r'''
**Answer.** All three held-out years stay inside both sampled corridor limits. The mean absolute annual budget error is **0.181 m/s**.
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
| Lag and order | A 5-day operational lag and the current-input regression give the best supported budget over the tested windows. Forecasts update daily under the tested guidance policy. |
| Sensor noise | White LSO sensor noise is the only injected random disturbance during the station-keeping run. Its temporal whiteness check passes. |
| Optical predictor G and H | No detectable burn–innovation association or serial correlation in standardized innovations at the tested lags. |
| Δv regression residuals | Velocity uncertainty has the largest descriptive input–residual CCF peak, with magnitude 0.26. Five-day errors show serial correlation in held-out rollouts 1 and 3. |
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
