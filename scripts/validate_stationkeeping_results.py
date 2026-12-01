"""Lightweight checks for generated station-keeping notebooks and outputs."""
import json
from pathlib import Path

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / 'notebooks'
OUT = ROOT / 'artifacts' / 'stationkeeping'

notebooks = sorted(NOTEBOOK_DIR.glob('*.ipynb'))
assert notebooks, 'No notebooks found'
for path in notebooks:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert code_cells, f'{path.name}: no code cells'
    for cell in code_cells:
        assert cell.execution_count is not None, f'{path.name}: code cell was not executed'
        assert not any(output.output_type == 'error' for output in cell.outputs), (
            f'{path.name}: cell execution error'
        )
    inline_figures = sum(
        'image/png' in output.get('data', {})
        for cell in code_cells
        for output in cell.outputs
    )
    print(path.name, 'executed code cells:', len(code_cells),
          'inline figures:', inline_figures)

figure_dir = OUT / 'figures'
figures = sorted(figure_dir.glob('*.png')) if figure_dir.exists() else []
assert figures, 'No saved figures found'
assert all(path.stat().st_size > 0 for path in figures), 'A saved figure is empty'
print('Saved figures:', len(figures))

summary = json.loads((OUT / 'rolling_cost_summary.json').read_text(encoding='utf-8'))
years = summary['rollouts']
limits = np.asarray(summary['corridor_limits'])
assert summary['horizon'] in (5, 10, 15)
assert len(years) >= 2 and len({q['seed'] for q in years}) == len(years)
for year in years:
    day, actual, forecast = (np.asarray(year[name]) for name in ('edges', 'realized', 'forecast'))
    assert day.shape == actual.shape == forecast.shape
    assert np.isfinite([day, actual, forecast]).all()
    assert day[0] == actual[0] == forecast[0] == 0
    assert np.isclose(day[-1], 365.25)
    assert np.allclose(np.diff(day)[:-1], summary['horizon'])
    assert 0 < np.diff(day)[-1] <= summary['horizon']
    assert np.isclose(np.diff(day)[-1], summary['final_window'])
    assert np.all(np.diff(actual) >= 0) and np.all(np.diff(forecast) >= 0)
    if year['first_exit'] is not None:
        assert 0 <= year['first_exit'] <= day[-1]
    corridor_days = np.asarray(year['corridor_edges'])
    peaks = np.asarray(year['corridor_peaks'])
    assert peaks.shape == (len(corridor_days)-1, 2)
    assert np.isfinite(peaks).all() and (peaks >= 0).all()
    assert corridor_days[0] == 0 and np.isclose(corridor_days[-1], day[-1])
    assert np.allclose(np.diff(corridor_days)[:-1], 1.)
    assert 0 < np.diff(corridor_days)[-1] <= 1.
    assert bool(np.any(peaks > limits)) == (year['first_exit'] is not None)
print(f'Validated disjoint rolling annual backtests for {len(years)} independent test rollouts.')
