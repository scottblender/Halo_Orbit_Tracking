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

The **operational system lag** is the 5-, 10-, or 15-day window over which we budget commanded $\Delta v$. We test those planning windows as candidate burn cadences for budgeting. Forecasts update daily, and the same guidance policy determines actual burn timing at every candidate lag. Use the estimated departure from the nominal NRHO, state uncertainty, and orbital phase. The forecast is a fuel-budget estimate under the fixed guidance policy. Notebook 02 checks it on held-out trajectories and reports the one-year cost and corridor performance.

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
('md', r'''
### Stationarity of the forecast features

Read the ADF and KPSS columns together for each row. ADF rejection is evidence against a unit root. Failure to reject leaves the unit-root question open. KPSS rejection is evidence against level stationarity. Count joint support only when ADF rejects and KPSS does not reject on the **same rollout**. The phase coordinates are deterministic and are shown over time. The shaded band shows pointwise mean ± one standard deviation across rollouts. The two flag columns count rollouts with at least one of four segment means or variances outside the Studio 06 correlation-adjusted pointwise bands.
'''),
('code', '''
rows = cr.feature_moments(records['training'], OUT/'figures')
table(['Forecast feature','ADF conclusion','KPSS conclusion','Joint reading',
       'Mean flag','Variance flag'], rows)
by_feature = {row[0]: row[1:] for row in rows}
for name in cf.FEATURES[6:8]:
    adf, kpss, _, mean, variance = by_feature[name]
    display(Markdown(f'**{name}.** ADF and KPSS results vary across training rollouts. '
                     f'ADF: {adf}. KPSS: {kpss}. The segment checks flag shifts in '
                     f'the mean in {mean} and in variance in {variance}.'))
cr.feature_acfs(records['training'], OUT/'figures')
'''),
('md', r'''
### Welch spectra, coherence, and frequency response

Use each feature and executed daily burn cost to screen for shared frequencies. Welch PSD locates spectral power. Coherence measures the strength of linear association at each frequency. The pairwise FRF estimates gain and phase where coherence reaches 0.8, a descriptive cutoff. State, uncertainty and burn cost evolve together under the executed policy. Read supported bins as closed-loop associations.
'''),
('code', '''
cr.spectral_screen(records['training'], OUT/'figures')
'''),
('md', r'''
## 2. Structure — predict the cost over a fixed lag

The output is $\sum\|\Delta\mathbf v_k\|$ for burns in the half-open window $[t,t+H)$. It is the cost that this fixed guidance policy incurs, including costs in windows where the policy fails the corridor. Record failures separately. The predictors use signed position and velocity departures, position and velocity uncertainty $\sqrt{\mathrm{tr}(P_{\rm pos})}$ and $\sqrt{\mathrm{tr}(P_{\rm vel})}$, and sine and cosine of phase. The two uncertainty features are RMS spreads derived from the covariance. The forecast also receives the six estimated departure components. LSO angles are measurements used upstream to form those estimates. The simulated NRHO dynamics are nonlinear and the local state transition changes with orbital phase. At a burn, velocity changes impulsively and position is continuous. The subsequent departure evolves under the orbit dynamics. Those properties motivate including phase in the regression and limit interpretation of a single linear FRF.

## 3. Orders — compare current-state and history models

Compare a constant budget, departure alone, departure plus phase, all current features, and all current features plus executed burn cost over the preceding five days. Early forecasts use the history available since rollout start. That extra feature tests one form of memory. These feature sets define regression order. The optional history feature tests whether recent commanded cost adds predictive information at a fixed operational lag. The simulator injects noise at the LSO measurements, and navigation propagates that uncertainty into the forecast features. The budget regression fits a conditional cost and calibrates its errors empirically. Notebook 02 tests their remaining temporal structure.

## 4. Estimate — select on training and validation rollouts

Fit least squares on nonoverlapping training windows. Use nominal Gaussian BIC to compare regression sizes **within each lag**, where candidates share the same target and training windows. Consecutive windows in one rollout can still be dependent, so use BIC as a complexity diagnostic. Choose operational system lag using validation MAE relative to a same-lag constant budget on common forecast dates. Treat scores within one percentage point of the best baseline-relative MAE as comparable. Within that tolerance, prefer a shorter lag and then lower BIC. Estimate the 90% forecast interval from the validation errors. Nonnegative forecasts enforce the physical cost bound.
'''),
('code', '''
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
('md', r'''
### Summary — model to take into held-out validation

Use the selected operational lag for short-window forecasts and reserve the year for aggregate reporting. Check forecast residuals, cumulative cost, and corridor compliance next on unseen rollouts.
''')]



MODEL = [
('md', r'''
# 2. Validate the forecast and check the full-year corridor

Use the model and operational system lag selected on independent validation rollouts. Apply them to three untouched one-year trajectories. The year is the reporting period. The forecasts are issued from the information available at each window start.
'''),
('code', SETUP+'''
selected, candidates = cf.compare_models(records)
display(Markdown(f"**Frozen forecast.** {selected['name']} · {selected['horizon']}-day operational system lag. "
                 "Use the same fixed guidance policy as in training."))
'''),
('md', r'''
## 5. Validate — test on unseen one-year rollouts

Use the selected model and its same-horizon constant benchmark. Check input–output correlation against realized future cost and input–residual correlation against forecast error. Positive lead means the feature occurs earlier. Overlapping daily windows and orbital phase can induce correlations, so treat the CCF peaks as descriptive. Compare the frozen models for all three horizons again on common test dates. Report the chosen model on all its eligible test windows in the scatter plot.
'''),
('code', '''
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
('md', r'''
### Residual whiteness

The recovered sensor draws test the simulated measurement noise. Budget errors test remaining forecast dependence after the regression. Use disjoint cost windows for the budget ACF so adjacent values share no burns. The two ACFs use different time scales.
'''),
('code', '''
from halo_tracking import lso_diagnostics as ld
from halo_tracking import lso_evidence as evidence
training = optical['training']
noise = training.angles - evidence.ideal_angles_at_truth(orbit, training)
noise[..., 0] = sk.wrap(noise[..., 0])
noise = noise.reshape(*noise.shape[:2], -1)/sk.ARCSEC
sensor = ld.residual_report(noise, training.u, orbit.settings['residual_lags'])
cr.residual_acfs(noise, sensor, test, selected['horizon'], orbit.dt_s/3600, OUT/'figures')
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
