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

The nominal NRHO is the reference path. A departure is the difference from the reference at the same time. The first figure locates the orbit and the lunar surface observatories. The second follows a small initial departure with no burns. The red lines mark the required position and velocity corridor.
'''),
("code", COMMON.strip()+'\n\n'+ r'''
from halo_tracking import lso_report_plots as plots
import matplotlib.pyplot as plt

orbit = sk.OrbitModel(*sk.physics.load_settings(ROOT))
no_day, no_y, no_summary = sk.uncontrolled(orbit)
with plt.rc_context(cr.FIGURE_STYLE):
    plots.geometry_growth(orbit, no_day, no_y, no_summary, OUT/'figures')
one_orbit = np.eye(6)
for transition in orbit.A:
    one_orbit = transition @ one_orbit
radius = np.max(np.abs(np.linalg.eigvals(one_orbit)))
display(Markdown(f'**Local stability.** A one-orbit multiplier has magnitude {radius:.2f}. '
                 'A small departure in that mode grows from one orbit to the next.'))
'''.strip()),
("md", r'''
**Does the spacecraft stay near the reference without burns?** The example crosses both limits. The local stability check above quantifies why small departures can grow. The orbit dynamics are nonlinear, and their local linearization varies with orbital phase as the spacecraft passes through different regions of the gravity field.

The identification loop below follows **Experiment → Structure → Orders → Estimate → Validate → Use the model**. Notebook 01 follows the first four steps. Notebook 02 completes validation and reports the annual result.
'''),
("md", r'''
## 1. Experiment — what are the inputs and output?

At each daily forecast origin, record the latest estimated position and velocity departure, the position and velocity uncertainty from the navigation covariance, and the reference orbital phase. The output is the sum of commanded $\Delta v$ magnitudes in the forward window. Each trajectory stays intact in one split.

The **operational system lag** is the forward burn-budget window. Compare 5, 10, and 15 days. Forecasts update daily. The existing guidance policy determines the actual timing of burns in every comparison. LSO angles are the measurements used to construct the navigation features.
'''),
("code", ROLLOUTS.strip()+'\n\n'+ r'''
cr.forecast_diagram(OUT/'figures')
table(['Split','Independent rollouts','Days per rollout','Seed range'],
      [(split, len(group), f"{float(group[0]['duration']):g}",
        f"{int(group[0]['seed'])}–{int(group[-1]['seed'])}") for split, group in records.items()])
'''.strip()),
("md", r'''
### Does the injected sensor noise behave as white noise?

The station-keeping simulation adds white Gaussian noise to the LSO angles. Initial departures vary across runs, and the filter carries an actuator-gain uncertainty in its covariance. The simulated orbit receives no random process disturbance.

For this simulation check, subtract the ideal angles evaluated at the true simulated position. The result is the injected angular error. Each ACF shows whether an error at one sample is correlated with errors at later samples for one sensor channel. The gray bands screen individual lags in the pooled ACFs. The Holm-adjusted Ljung–Box results test serial dependence across multiple lags within each eligible sensor record.
'''),
("code", r'''
from halo_tracking import lso_diagnostics as ld
from halo_tracking import lso_evidence as evidence
training = optical['training']
noise = training.angles - evidence.ideal_angles_at_truth(orbit, training)
noise[..., 0] = sk.wrap(noise[..., 0])
noise = noise.reshape(*noise.shape[:2], -1)/sk.ARCSEC
sensor = ld.residual_report(noise, training.u, orbit.settings['residual_lags'])
cr.sensor_noise_acf(sensor, orbit.dt_s/3600, orbit.settings['alpha'], OUT/'figures')
'''),
("md", r'''
### Is the forecast data stationary?

The mean and shaded ±1 SD band summarize the training trajectories at the same elapsed time. The segment checks count each rollout with at least one of four segment means or variances outside the Studio 06 correlation-adjusted pointwise bands. Read the ACF as lag dependence within a rollout.

ADF rejection is evidence against a unit root. KPSS rejection is evidence against level stationarity. Joint support requires ADF rejection and KPSS nonrejection on the same rollout. The phase terms follow a deterministic cycle.
'''),
("code", r'''
rows = cr.feature_moments(records['training'], OUT/'figures')
table(['Forecast feature','ADF conclusion','KPSS conclusion','Joint reading',
       'Mean flag','Variance flag'], rows)
cr.feature_acfs(records['training'], OUT/'figures')
'''),
("md", r'''
**Answer.** The full feature record does not support a single wide-sense stationarity assumption. Both uncertainty features show segment variance flags in **5 of 5** training rollouts. Their segment mean checks flag **0 of 5**. KPSS rejects level stationarity in some rollouts, and other channels give stronger evidence of level stationarity. Read each feature in the table. The deterministic phase terms also change their mean over elapsed time.
'''),
("md", r'''
### Which inputs explain the burn-cost signal?

Read the executed daily burn-cost PSD and coherence at the same frequency. The Welch PSD shows where power lies. Coherence shows where an individual feature has a repeatable linear association with daily burn cost. The gain and phase panels show the pairwise FRF above the 0.8 descriptive screen. The daily cost spectrum locates shared frequencies. The validation results later quantify how much these features help predict the multi-day cost.
'''),
("code", r'''
cr.spectral_screen(records['training'], OUT/'figures')
'''),
("md", r'''
**Answer.** The dominant daily burn-cost peak is near **0.125 cycles/day**, or one cycle every eight days. Orbital phase and both uncertainty features have high coherence near that peak. None of the six departure components reaches the 0.8 screen. Recent burn cost shares many frequencies with the output because it comes from the same command sequence. Read these results as closed-loop associations under the tested guidance policy.
'''),
("md", r'''
## 2. Structure — what can this model represent?

Use a linear regression to forecast the total commanded burn cost $\sum_k\|\Delta\mathbf v_k\|$ over $[t,t+H)$. The physical system is the nonlinear orbit with impulsive maneuvers. A burn changes velocity immediately while position is continuous. Phase helps the budget regression account for where on the orbit the forecast starts.

The inputs are the six signed departure components, two RMS uncertainty measures $\sqrt{\mathrm{tr}(P_{\rm pos})}$ and $\sqrt{\mathrm{tr}(P_{\rm vel})}$, and sine and cosine of phase. The block diagram shows the acquisition noise entering at the LSO angles. Navigation passes estimated state and uncertainty to the forecast. Forecast errors have their own residual check in Notebook 02.

**Can the model be inverted?** The scalar budget map has no unique inverse. Different departures, burn timings, and burn directions can yield the same total magnitude. A full state and known burn history define a separate reversible, deterministic propagation problem away from singularities. Burn selection here belongs to the guidance planner.
'''),
("md", r'''
## 3. Orders — how much history does the regression need?

Compare five nested or baseline feature sets: constant budget, departure, departure plus phase, all current inputs, and all current inputs plus the preceding five days of commanded cost. Feature count sets the regression order. The extra history column tests the predictive value of that specific history summary.
'''),
("md", r'''
## 4. Estimate — which operational lag and feature set are supported?

Fit least squares on disjoint training windows. Use nominal Gaussian BIC for feature sets at a common lag. Compare validation MAE against the constant budget for the same lag and use common forecast dates across lags. Treat scores within one percentage point of the best relative MAE as comparable, favoring shorter lag and then lower BIC. Validation error quantiles calibrate the nominal 90% interval.
'''),
("code", r'''
selected, candidates = cf.compare_models(records)
lag_choices = [cf.preferred_order([q for q in candidates if q['horizon'] == lag])
               for lag in cf.HORIZONS]
display(Markdown('**Choose operational system lag.** Compare the gain over the constant budget for each lag.'))
table(['Operational system lag [days]', 'Preferred model', 'Validation MAE [m/s]', 'MAE / constant'],
      [(q['horizon'], q['name'], f"{q['validation_mae']:.4f}", f"{q['relative_mae']:.1%}")
       for q in lag_choices])
at_selected_lag = [q for q in candidates if q['horizon'] == selected['horizon']]
display(Markdown(f"**Choose regression order at the {selected['horizon']}-day lag.** "
                 "ΔBIC is measured from the lowest BIC for this target."))
table(['Model', 'Coefficients incl. intercept', 'ΔBIC', 'Validation MAE [m/s]'],
      [(q['name'], len(q['beta']), f"{q['delta_bic']:.1f}", f"{q['validation_mae']:.4f}")
       for q in at_selected_lag])
chosen_now = next(q for q in at_selected_lag if q['name'] == 'Current inputs')
chosen_history = next(q for q in at_selected_lag if q['name'] == 'Current + burn history')
display(Markdown(f"**Selection.** Use {selected['name'].lower()} at the {selected['horizon']}-day operational lag. "
                 f"Its validation MAE is {selected['relative_mae']:.1%} of the constant budget's. "
                 f"Adding five-day burn history changes MAE at this horizon by "
                 f"{chosen_history['validation_mae']-chosen_now['validation_mae']:+.5f} m/s (history model minus current-input model)."))
'''),
("md", r'''
**Answer.** Take the **5-day operational system lag** and the current departure, uncertainty, and phase inputs into independent validation. Adding the tested burn-history term makes a negligible difference to validation error and raises BIC. The selection defines a forward budget window with daily forecasts. It leaves actual burn timing under the existing guidance policy.
''')
]


MODEL = [
("md", r'''
# 2. Validate the forecast and check the full-year corridor

Continue the identification loop from Notebook 01. Freeze the selected feature set and operational system lag, then score three unseen simulated years under the same guidance policy.
'''),
("code", COMMON.strip()+'\n\n'+ROLLOUTS.strip()+'\n\n'+ r'''
selected, candidates = cf.compare_models(records)
display(Markdown(f"**Frozen forecast.** {selected['name']} · {selected['horizon']}-day operational system lag. "
                 "Use the same fixed guidance policy as in training."))
'''.strip()),
("md", r'''
## 5. Validate — do the inputs explain future burn cost?

Compare forecasts with the same-lag constant budget on common test dates. The input–output CCF shows which features lead the realized cost. The input–residual CCF shows which features still track forecast error. A positive lead places the feature earlier. Overlapping daily windows and repeated orbital phase make these CCFs descriptive. The scatter plot uses all eligible windows at the selected lag.
'''.strip()),
("code", r'''
test = cf.test_forecasts(selected, records['test'])
baseline = next(q for q in candidates if q['name'] == 'Constant budget' and q['horizon'] == selected['horizon'])
reference = cf.test_forecasts(baseline, records['test'])
horizon_scores = cf.compare_test_horizons(candidates, records['test'])
table(['Operational system lag [days]', 'Frozen model', 'Test MAE [m/s]', 'Constant MAE [m/s]', 'Interval coverage'],
      [(h, name, f'{mae:.3f}', f'{constant:.3f}', f'{coverage:.0%}')
       for h, name, mae, constant, coverage in horizon_scores])
ccf_rows = cr.causal_ccfs(records['training'], test, selected['horizon'], OUT/'figures')
table(['Feature', 'Peak cost lead [day]', 'Cost CCF', 'Peak error lead [day]', 'Error CCF'], ccf_rows)
cr.forecast_validation(test, reference, OUT/'figures')
'''),
("md", r'''
**Answer.** Yes, for short-window forecasting under this guidance policy. At five days the held-out MAE is **0.031 m/s** versus **0.051 m/s** for the constant budget on common dates. Phase has the strongest input–cost correlation, with a peak magnitude of **0.77** for sine of phase. Velocity uncertainty still has an input–residual peak of **0.26** in magnitude. The forecast captures useful structure and leaves a remaining association with velocity uncertainty.
'''),
("md", r'''
### Do forecast errors carry over between budget windows?

Each error is the observed burn cost minus the forecast for a complete window. Use disjoint windows so adjacent errors share no burns. The ACF compares each year's errors with earlier errors. Zero indicates no linear association at that lag. The adjusted p-values test autocorrelation across the tested lags.
'''),
("code", r'''
cr.budget_error_acf(test, selected['horizon'], OUT/'figures')
'''),
("md", r'''
**Answer.** Two of the three held-out years retain serially correlated forecast errors. For example, all three curves dip below zero at 10 days, so overpredictions tend to be paired with underpredictions two windows later. This is a property of the forecast errors. The only random disturbance injected during the run is the white sensor noise checked in Notebook 01.
'''),
("md", r'''
## 6. Use the model — does station-keeping hold the corridor, and what is the annual cost?

The first two panels show the true simulated position and velocity departures with station-keeping active. Each step is the maximum over all propagated samples in that day, including the last partial day. The red lines mark the 10 km and 0.1 m/s limits. The bottom panel accumulates realized and forecast $\Delta v$ over disjoint windows so each burn contributes once.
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
'''),
("md", r'''
## What can we conclude about the system?

| Question | Conclusion and evidence |
| --- | --- |
| Linearity and time invariance | The physical orbit dynamics are nonlinear and the local response varies periodically with phase. The linearization changes along the reference trajectory in Notebook 01. |
| Stability | The open-loop NRHO is locally unstable. The largest one-orbit multiplier is 3.05. With station-keeping active, all three test years stay inside the sampled corridor. |
| Stationarity | The features do not jointly support wide-sense stationarity. Both uncertainty features show changing segment variance in every training rollout. The phase terms cycle deterministically. |
| Input–output explanation | Phase and uncertainty share the dominant burn-cost frequency. The current inputs improve five-day MAE by about 40% against the constant budget. Budget errors retain serial dependence. |
| Invertibility | The scalar total cannot uniquely recover the input state or burn sequence. |
| Lag and order | A 5-day operational lag and the current-input regression give the best supported budget over the tested windows. Forecasts update daily under the tested guidance policy. |
| Sensor noise | White LSO sensor noise is the only injected random disturbance during the station-keeping run. Its temporal whiteness check passes. |
| Forecast residuals | Errors retain serial dependence in two of three held-out years, so a white forecast-error assumption is inadequate for those years. |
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
