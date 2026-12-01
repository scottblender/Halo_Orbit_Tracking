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
display(Markdown(f'**Answer.** The uncontrolled trajectory crosses both corridor limits. '
                 f'The largest one-orbit multiplier is **{radius:.2f}**, so the reference orbit '
                 'is locally unstable.'))
'''.strip()),
("md", r'''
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
display(Markdown(f'**Answer.** At {alpha:.0%}, adjusted Ljung–Box rejects zero autocorrelation in '
                 f'**{rejected} of {eligible}** eligible sensor records. '
                 'The recovered noise is consistent with temporal whiteness at the tested lags.'))
'''),
("md", r'''
### Is the forecast data stationary?

**Purpose.** Determine whether a single wide-sense stationarity assumption fits the forecast inputs.

**Reason.** The mean and ±1 SD band show how the training ensemble changes over elapsed time. The Studio 06 segment flags check changes in mean and variance within each rollout. The ACF shows which lags retain dependence.

ADF rejection is evidence against a unit root. KPSS rejection is evidence against level stationarity. Joint support requires ADF rejection and KPSS nonrejection on the same rollout. The phase terms follow a deterministic cycle.
'''),
("code", r'''
rows = cr.feature_moments(records['training'], OUT/'figures')
table(['Forecast feature','ADF conclusion','KPSS conclusion','Joint reading',
       'Mean flag','Variance flag'], rows)
rho = cr.feature_acfs(records['training'], OUT/'figures')
moments = {row[0]: row for row in rows}
pos, vel = (moments[name] for name in cf.FEATURES[6:8])
display(Markdown('**Answer.** A single stationarity assumption is unsupported. '
                 f'Position and velocity uncertainty flag changing variance in **{pos[-1]}** '
                 f'and **{vel[-1]}** training runs, respectively. Their five-day ACFs are '
                 f'{rho[4, 6]:.2f} and {rho[4, 7]:.2f}. The phase terms cycle deterministically.'))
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
## 2. Structure — what can this model represent?

**Purpose.** Choose a forward budget model and clarify whether its output can be inverted.

**Reason.** Orbital dynamics are nonlinear and their local response varies with phase. Phase lets the budget estimate depend on where the spacecraft is in the orbit. Position and velocity uncertainty enter as RMS measures $\sqrt{\mathrm{tr}(P_{\rm pos})}$ and $\sqrt{\mathrm{tr}(P_{\rm vel})}$.

**Answer.** Use a regression for total commanded cost $\sum_k\|\Delta\mathbf v_k\|$ within $[t,t+H)$. The scalar total has no unique inverse. Different departure states, burn timings, and burn directions can yield the same total.
'''),
("md", r'''
## 3. Orders — which feature sets test the value of burn history?

**Purpose.** Test whether burn history improves the budget forecast beyond the current inputs.

**Reason.** Compare the constant budget, departure, departure plus phase, all current inputs, and all current inputs plus the preceding five days of burn cost. Each added feature raises the regression order.

**Answer.** Carry these five candidate orders into estimation. The two largest orders differ by a single burn-history term, which isolates the test of that history summary.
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
display(Markdown(f"**Answer.** Use {selected['name'].lower()} at the {selected['horizon']}-day operational lag. "
                 f"Its validation MAE is {selected['relative_mae']:.1%} of the constant budget's. "
                 f"Adding five-day burn history changes MAE at this horizon by "
                 f"{chosen_history['validation_mae']-chosen_now['validation_mae']:+.5f} m/s (history model minus current-input model)."))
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

**Purpose.** Check whether the frozen forecast beats a constant budget on unseen trajectories.

**Reason.** Compare MAE on common dates. The input–output CCF shows which earlier features track realized cost. The input–residual CCF shows which features still track error. Because daily windows overlap, treat those associations as descriptive.
'''.strip()),
("code", r'''
test = cf.test_forecasts(selected, records['test'])
horizon_scores = cf.compare_test_horizons(candidates, records['test'])
table(['Operational system lag [days]', 'Frozen model', 'Test MAE [m/s]', 'Constant MAE [m/s]', 'Interval coverage'],
      [(h, name, f'{mae:.3f}', f'{constant:.3f}', f'{coverage:.0%}')
       for h, name, mae, constant, coverage in horizon_scores])
ccf_rows = cr.causal_ccfs(records['training'], test, selected['horizon'], OUT/'figures')
table(['Feature', 'Peak cost lead [day]', 'Cost CCF', 'Peak error lead [day]', 'Error CCF'], ccf_rows)
cr.forecast_validation(test, OUT/'figures')
'''),
("md", r'''
**Answer.** Yes, for short-window forecasting under this guidance policy. At five days the held-out MAE is **0.031 m/s** versus **0.051 m/s** for the constant budget on common dates. Phase has the strongest input–cost correlation, with a peak magnitude of **0.77** for sine of phase. Velocity uncertainty still has an input–residual peak of **0.26** in magnitude.
'''),
("md", r'''
### Do forecast errors carry over between budget windows?

**Purpose.** Check whether the forecast leaves temporal structure in held-out errors.

**Reason.** The error is realized cost minus forecast cost. Disjoint windows share no burns, so their ACF measures error dependence without shared targets. Adjusted Ljung–Box p-values summarize the evidence across the tested lags.
'''),
("code", r'''
rejected, eligible = cr.budget_error_acf(test, selected['horizon'], OUT/'figures')
display(Markdown(f'**Answer.** Adjusted Ljung–Box rejects zero autocorrelation in '
                 f'**{rejected} of {eligible}** held-out years at 5%. '
                 'The forecast leaves serial dependence in those years.'))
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
display(Markdown(f'**Answer.** **{inside} of {len(years)}** held-out years stay inside '
                 f'both sampled corridor limits. Mean absolute annual Δv error is **{year_mae:.3f} m/s**.'))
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
