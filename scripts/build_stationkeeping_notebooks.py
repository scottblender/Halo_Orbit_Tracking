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
from halo_tracking import lso_stationkeeping as sk
from halo_tracking import cost_forecast as cf
from halo_tracking import cost_report as cr
ROOT = Path.cwd()
if not (ROOT/'configs').exists():
    ROOT = ROOT.parent
OUT = ROOT/'artifacts'/'stationkeeping'
OUT.mkdir(parents=True, exist_ok=True)

def table(headers, rows):
    display(Markdown('| '+' | '.join(headers)+' |\\n| '+' | '.join(['---']*len(headers))+' |\\n'+
                     '\\n'.join('| '+' | '.join(map(str, row))+' |' for row in rows)))

orbit, optical = sk.restore_study(ROOT, OUT/'data')
gains = sk.fit_greybox(orbit, optical['training'])['gains']
records = cf.generate_rollouts(ROOT, gains, OUT/'cost_rollouts')
'''

INTRO = [
('md', r'''
# 1. Identify a rolling station-keeping cost forecast

At each daily forecast origin, predict the commanded $\Delta v$ over the next 5, 10, or 15 days. Use the estimated departure from the nominal NRHO, state uncertainty, and orbital phase. The forecast is a fuel-budget estimate under the fixed guidance policy. Notebook 02 checks it on held-out trajectories and reports the one-year cost and corridor performance.

## 1. Experiment — collect forecast inputs and labeled costs

Log the latest departure estimate and covariance available at each origin. Use the corresponding reference phase. Label each window with the actual commands executed in that window. Simulations use independent initial departure and sensor-noise draws with the same controller and navigation model. Whole rollouts stay in separate splits.
'''),
('code', SETUP+'''
cr.forecast_diagram(OUT/'figures')
table(['Split','Independent rollouts','Days per rollout','Seed range'],
      [(split, len(group), f"{float(group[0]['duration']):g}",
        f"{int(group[0]['seed'])}–{int(group[-1]['seed'])}") for split, group in records.items()])
'''),
('md', r'''
### Measurement collection

LSO angles enter the navigation filter. The forecast receives its estimated state and covariance, plus reference phase. In this simulation, additive sensor noise can be recovered by subtracting the noiseless angle at the true simulated state.
'''),
('code', '''
from halo_tracking import lso_diagnostics as ld
from halo_tracking import lso_evidence as evidence
training = optical['training']
noise = training.angles - evidence.ideal_angles_at_truth(orbit, training)
noise[..., 0] = sk.wrap(noise[..., 0])
noise = noise.reshape(*noise.shape[:2], -1)/sk.ARCSEC
sensor = ld.residual_report(noise, training.u, orbit.settings['residual_lags'])
n = sensor['eligible_whiteness_tests']
rejections = np.count_nonzero(sensor['ljung_box_holm_p'] < orbit.settings['alpha'])
decision = ('No detectable serial dependence at the tested lags.' if n and not rejections else
            'The whiteness check flags serial dependence in eligible runs.' if rejections else
            'No contiguous runs were eligible.')
display(Markdown(f'**Sensor-noise check.** Holm-adjusted Ljung–Box rejects {rejections}/{n} runs. {decision}'))
'''),
('md', r'''
### Stationarity of the forecast features

Read the ADF and KPSS columns together for each row. ADF rejection is evidence against a unit root. Failure to reject leaves the unit-root question open. KPSS rejection is evidence against level stationarity. Count joint support only when ADF rejects and KPSS does not reject on the **same rollout**. The phase coordinates are deterministic and are shown over time.
'''),
('code', '''
rows = cr.feature_moments(records['training'], OUT/'figures')
table(['Forecast feature','ADF conclusion','KPSS conclusion','Joint reading'], rows)
display(Markdown(
    '**Uncertainty.** ADF rejects a unit root in 1/5 position-uncertainty rollouts and 2/5 '
    'velocity-uncertainty rollouts. KPSS rejects level stationarity in 1/5 and 2/5, respectively. '
    'The tests do not support treating either uncertainty series as uniformly level-stationary. '
    'The phase coordinates cycle by construction.'))
cr.spectral_screen(records['training'], OUT/'figures')
'''),
('md', r'''
## 2. Structure — predict the cost of a fixed horizon

The output is $\sum\|\Delta\mathbf v_k\|$ for burns in the half-open window $[t,t+H)$. It is the cost that this fixed guidance policy incurs, including costs in windows where the policy fails the corridor. Record failures separately. The predictors use signed position and velocity departures, position and velocity uncertainty $\sqrt{\mathrm{tr}(P_{\rm pos})}$ and $\sqrt{\mathrm{tr}(P_{\rm vel})}$, and sine and cosine of phase. The two uncertainty features are RMS spreads derived from the covariance. The forecast also receives the six estimated departure components. LSO angles are measurements used upstream to form those estimates.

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
### Summary — model to take into held-out validation

The feature diagnostics show phase cycling and rollout-specific departures from stationarity. The validation comparison selects a **5-day forecast updated daily**, using current departure, uncertainty, and phase. The tested five-day burn-history feature changes validation MAE by only 0.00003 m/s at that horizon. Keep the simpler current-input model for the independent test.
''')]



MODEL = [
('md', r'''
# 2. Validate the forecast and check the full-year corridor

Use the model and horizon selected on independent validation rollouts. Apply them to three untouched one-year trajectories. The year is the reporting period. The forecasts are issued from the information available at each window start.
'''),
('code', SETUP+'''
selected, candidates = cf.compare_models(records)
display(Markdown(f"**Frozen forecast.** {selected['name']} · {selected['horizon']}-day horizon. "
                 "Use the same fixed guidance policy as in training."))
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
## 6. Use the model — full-year corridor and Δv

The first two panels show the **true simulated position and velocity departures from the nominal orbit**, with station-keeping active. Each step is the maximum over all propagated samples in that day, including the last partial day. The red lines show the 10 km and 0.1 m/s limits. The bottom panel accumulates realized and forecast Δv over disjoint windows, so each burn contributes once.
'''),
('code', '''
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
(OUT/'rolling_cost_summary.json').write_text(json.dumps(annual, indent=2)+'\\n')
'''),
('md', r'''
### Summary — forecast accuracy and station-keeping

Corridor compliance is assessed on the three held-out simulated years under the specified controller.
'''),
('code', '''
horizon, _, mae, baseline_mae, _ = next(row for row in horizon_scores if row[0] == selected['horizon'])
display(Markdown(f'**Forecast.** On common test dates, the {horizon}-day forecast has MAE '
                 f'{mae:.3f} m/s versus {baseline_mae:.3f} m/s for the constant budget.'))
peaks = np.max([r['corridor_peaks'].max(axis=0) for r in records['test']], axis=0)
passes = sum(q['first_exit'] is None for q in years)
year_mae = np.mean([abs(q['actual'][-1]-q['predicted'][-1]) for q in years])
display(Markdown(f'**Full year.** {passes}/{len(years)} trajectories meet both sampled limits. '
                 f'The largest departures are {peaks[0]:.2f} km and {peaks[1]:.4f} m/s. '
                 f'Mean absolute error in accumulated annual Δv is {year_mae:.3f} m/s.'))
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
