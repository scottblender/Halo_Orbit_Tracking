"""Forecast fixed-window station-keeping cost under the existing guidance policy."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import lso_stationkeeping as sk

HORIZONS = (5, 10, 15)
MAE_TOLERANCE = .01  # One percentage point of constant-budget validation MAE.
FEATURES = (
    'x position deviation [km]', 'y position deviation [km]', 'z position deviation [km]',
    'x velocity deviation [m/s]', 'y velocity deviation [m/s]', 'z velocity deviation [m/s]',
    'Position uncertainty [km]', 'Velocity uncertainty [m/s]',
    'sin(phase)', 'cos(phase)', 'Past 5-day Δv [m/s]',
)
MODELS = {'Constant budget': (), 'Departure': tuple(range(6)),
          'Departure + phase': (*range(6), 8, 9),
          'Current inputs': tuple(range(10)), 'Current + burn history': tuple(range(11))}
EXPERIMENTS = (('training', 5, 120.), ('validation', 3, 120.), ('test', 3, 365.25))


def _rollout(request):
    root, gains, seed, duration, target = request
    orbit = sk.OrbitModel(*sk.physics.load_settings(root))
    settings = orbit.settings
    rng = np.random.default_rng(seed)
    initial = rng.normal(size=6)*np.repeat(
        [settings['initial_position_sigma_km'], settings['initial_velocity_sigma_m_s']], 3)
    result = sk.stationkeeping_trial(orbit, gains, seed=seed, duration_days=duration,
                                    planning_stride_steps=settings['annual_planning_stride_steps'],
                                    stop_on_departure_cutoff=False, initial_departure=initial)
    if not result['summary']['completed'] or not np.isfinite(result['output']).all():
        raise RuntimeError(f'Incomplete cost rollout for seed {seed}')
    epochs = np.arange(len(result['navigation']))*orbit.dt_s/86400
    sample_day = np.arange(int(duration)+1, dtype=float)
    nav = np.searchsorted(epochs, sample_day, side='right')-1
    direction = 2*np.pi*(nav % orbit.n)/orbit.n
    uncertainty = np.sqrt(np.maximum(np.diagonal(result['covariance'][nav], axis1=1, axis2=2)
                                      .reshape(-1, 2, 3).sum(axis=-1), 0))
    impulse_days = result['burn_day']
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(result['commands'], axis=1))]
    recent = cumulative[np.searchsorted(impulse_days, sample_day)] - cumulative[
        np.searchsorted(impulse_days, np.maximum(sample_day-5, 0))]
    features = np.column_stack((result['navigation'][nav], uncertainty,
                                np.sin(direction), np.cos(direction), recent))
    pos = np.linalg.norm(result['output'][:, :3], axis=1)
    vel = np.linalg.norm(result['output'][:, 3:], axis=1)
    bad = ((pos > settings['position_limit_km']) | (vel > settings['velocity_limit_m_s']))
    corridor_edges, corridor_peaks = daily_corridor_peaks(result['day'], pos, vel, duration)
    # At year end include the last evaluated sample when checking the corridor.
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, seed=seed, duration=duration, x=features, start=sample_day,
                            burn_day=impulse_days, cumulative=cumulative,
                            exit_samples=result['day'][bad],
                            corridor_edges=corridor_edges, corridor_peaks=corridor_peaks)
    tmp.replace(target)


def daily_corridor_peaks(day, position, velocity, duration):
    """Retain each bin's peak from the complete sampled path, including year end."""
    edges = np.r_[np.arange(0., duration), duration]
    bins = np.minimum(np.searchsorted(edges, day, side='right')-1, len(edges)-2)
    peaks = np.full((len(edges)-1, 2), -np.inf)
    np.maximum.at(peaks, bins, np.column_stack((position, velocity)))
    if not np.isfinite(peaks).all():
        raise ValueError('A corridor time bin contains no propagated samples')
    return edges, peaks


def _has_corridor_peaks(path):
    with np.load(path, allow_pickle=False) as data:
        return 'corridor_edges' in data and 'corridor_peaks' in data


def generate_rollouts(root, gains, output):
    """Run independent seeded arcs and reuse only compatible completed outputs."""
    root, output = Path(root), Path(output)
    gains = np.asarray(gains, dtype=float)
    digest = hashlib.sha256(gains.tobytes())
    for name in ('configs/baseline.json', 'configs/stationkeeping.json'):
        digest.update((root/name).read_bytes())
    for name in ('lso_stationkeeping.py', 'stationkeeping.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    digest.update(b'daily-v1')
    output = output/digest.hexdigest()[:12]
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    requests = []
    for split, count, duration in EXPERIMENTS:
        paths[split] = []
        for index in range(count):
            seed = {'training': 31000, 'validation': 32000, 'test': 33000}[split]+index
            target = output/f'{split}_{seed}_{duration:g}.npz'
            paths[split].append(target)
            if not target.exists() or (split == 'test' and not _has_corridor_peaks(target)):
                requests.append((root, gains, seed, duration, target))
    if requests:
        workers = min(8, len(requests), len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                      else os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            list(executor.map(_rollout, requests))
    records = {}
    for split, group in paths.items():
        records[split] = []
        for path in group:
            with np.load(path, allow_pickle=False) as data:
                records[split].append({key: data[key] for key in data.files})
    return records


def window_data(record, horizon):
    """Half-open burn windows at integer-day origins; no future features."""
    start = record['start']
    usable = start+horizon <= float(record['duration'])+1e-9
    t, x = start[usable], record['x'][usable]
    left, right = (np.searchsorted(record['burn_day'], z) for z in (t, t+horizon))
    y = record['cumulative'][right]-record['cumulative'][left]
    lo = np.searchsorted(record['exit_samples'], t, side='left')
    hi = np.searchsorted(record['exit_samples'], t+horizon, side='right')
    return t, x, y, hi > lo


def fit_cost(records, horizon, name):
    """Fit an OLS budget model on nonoverlapping training windows."""
    columns = MODELS[name]
    step = int(np.ceil(horizon))
    groups = [window_data(record, horizon) for record in records]
    x = np.concatenate([z[1][::step, columns] for z in groups])
    y = np.concatenate([z[2][::step] for z in groups])
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.
    design = np.column_stack((np.ones(len(y)), (x-center)/scale))
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y-design@beta
    bic = len(y)*np.log(max(np.mean(residual**2), np.finfo(float).tiny))+(rank+1)*np.log(len(y))
    return dict(name=name, horizon=horizon, columns=columns, beta=beta, center=center, scale=scale,
                bic=float(bic), n=len(y))


def predict_cost(model, x):
    design = (x[..., model['columns']]-model['center'])/model['scale']
    return np.maximum(model['beta'][0]+design@model['beta'][1:], 0.)


def last_common_origin(records):
    """Return the last daily forecast origin shared by all candidate horizons."""
    return min(float(r['duration']) for r in records) - max(HORIZONS)


def compare_models(records):
    """Compare all horizons on common validation origins, keeping test data untouched."""
    stop_origin = last_common_origin(records['validation'])
    entries = []
    for horizon in HORIZONS:
        fits = [fit_cost(records['training'], horizon, name) for name in MODELS]
        low_bic = min(m['bic'] for m in fits)
        for model in fits:
            error = []
            for z in records['validation']:
                t, x, y, _ = window_data(z, horizon)
                use = t <= stop_origin
                error.append(y[use]-predict_cost(model,x[use]))
            error = np.concatenate(error)
            entries.append(dict(model, delta_bic=model['bic']-low_bic,
                                validation_mae=float(np.mean(abs(error))),
                                calibration=np.quantile(error, [.05, .95])))
        base_mae = entries[-len(fits)]['validation_mae']
        for model in entries[-len(fits):]:
            model['relative_mae'] = model['validation_mae']/max(base_mae, np.finfo(float).tiny)
    best = min(m['relative_mae'] for m in entries)
    comparable = [m for m in entries if m['relative_mae'] <= best+MAE_TOLERANCE]
    selected = min(comparable, key=lambda m: (m['horizon'], m['delta_bic']))
    return selected, entries


def test_forecasts(model, records):
    """Collect untouched daily rolling forecasts and their empirical intervals."""
    rows = []
    for record in records:
        starts, x, y, outside = window_data(record, model['horizon'])
        prediction = predict_cost(model, x)
        band = np.maximum(prediction[:, None]+model['calibration'], 0.)
        rows.append(dict(start=starts, x=x, actual=y, predicted=prediction,
                         outside=outside, interval=band))
    return rows


def preferred_order(models):
    """Choose a feature set within one lag from validation error and BIC."""
    best = min(m['relative_mae'] for m in models)
    comparable = [m for m in models if m['relative_mae'] <= best+MAE_TOLERANCE]
    return min(comparable, key=lambda m: m['delta_bic'])


def compare_test_horizons(selected, candidates, records):
    """Evaluate the frozen per-horizon selections at common test origins."""
    last = last_common_origin(records)
    results = []
    for horizon in HORIZONS:
        models = [m for m in candidates if m['horizon'] == horizon]
        choice = selected if horizon == selected['horizon'] else preferred_order(models)
        by_model = []
        for model in (choice, models[0]):
            windows = test_forecasts(model, records)
            actual = np.concatenate([w['actual'][w['start'] <= last] for w in windows])
            predicted = np.concatenate([w['predicted'][w['start'] <= last] for w in windows])
            band = np.concatenate([w['interval'][w['start'] <= last] for w in windows])
            by_model.append((np.mean(abs(actual-predicted)),
                             np.mean((actual >= band[:, 0]) & (actual <= band[:, 1]))))
        (mae, coverage), (constant, _) = by_model
        results.append((horizon, choice['name'], float(mae), float(constant), float(coverage)))
    return results


def annual_backtest(model, training, records):
    """Sum forecasts at nonoverlapping starts, refitting only for a final short window."""
    horizon = model['horizon']
    duration = float(records[0]['duration'])
    starts = np.arange(0, duration, horizon)
    widths = np.diff(np.r_[starts, duration])
    partial = fit_cost(training, widths[-1], model['name']) if widths[-1] != horizon else model
    forecasts = []
    for record in records:
        by_start = record['x'][starts.astype(int)]
        predicted = np.r_[predict_cost(model, by_start[:-1]), predict_cost(partial, by_start[-1])]
        edges = np.r_[starts, duration]
        actual = record['cumulative'][np.searchsorted(record['burn_day'], edges)]
        forecasts.append(dict(seed=int(record['seed']), days=edges, actual=actual,
                              predicted=np.r_[0., np.cumsum(predicted)], final_window=widths[-1],
                              first_exit=record['exit_samples'][0] if len(record['exit_samples']) else None))
    return forecasts


def correlations(groups, lags=15):
    """Separate arcs and use only causal feature-to-output pairs."""
    result = np.full((len(FEATURES), lags+1), np.nan)
    for lag in range(lags+1):
        a = np.concatenate([x[:len(x)-lag] for x, _ in groups])
        b = np.concatenate([y[lag:] for _, y in groups])
        a -= a.mean(axis=0)
        b -= b.mean()
        denom = np.linalg.norm(a, axis=0)*np.linalg.norm(b)
        np.divide(b@a, denom, out=result[:, lag], where=denom>0)
    return result
