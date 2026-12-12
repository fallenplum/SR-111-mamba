"""Native-unit K100 cell metrics, then equal-source macro; no tuning."""
from __future__ import annotations
import numpy as np
from views import require

WINDOWS = {'full': (101, 5000), 'near': (101, 200), 'mid': (201, 500),
           'far800': (501, 800), 'far1000': (501, 1000), 'tail': (1001, 5000)}

def dense_from_queries(query_values):
    y = np.asarray(query_values, np.float64)
    require(y.ndim == 2 and y.shape[1] == 128 and np.isfinite(y).all(), 'FINITE_128_QUERY_PREDICTIONS_REQUIRED')
    positions = np.arange(1, 5001)
    return np.stack([np.interp(positions, np.rint(np.linspace(101, 5000, 128)), row) for row in y])

def score(prediction, target_encoded, score_mask, domains, ids=None):
    p, y = np.asarray(prediction, np.float64), np.asarray(target_encoded, np.float64)
    m, d = np.asarray(score_mask), np.asarray(domains).astype(str)
    require(p.shape == y.shape == m.shape and p.ndim == 2 and p.shape[1] == 5000
        and m.dtype == np.bool_ and d.shape == (len(p),), 'SCORING_GEOMETRY')
    require(np.isfinite(p).all() and np.isfinite(y[m]).all(), 'NONFINITE_SCORED_VALUES')
    # Preserve the historical evaluator's FP32 conversion, then accumulate
    # errors in FP64. Encoded/native units are never silently interchanged.
    native_p = (np.float32(.8) + np.float32(.2) * p.astype(np.float32)).astype(np.float64)
    native_y = (np.float32(.8) + np.float32(.2) * y.astype(np.float32)).astype(np.float64)
    require(np.isfinite(native_p).all() and np.isfinite(native_y[m]).all(), 'NONFINITE_NATIVE_VALUES')
    m = m & (np.arange(5000)[None, :] >= 100) & (native_y > .01)
    rows, aggregates = [], {}
    for window, (left, right) in WINDOWS.items():
        ww = m.copy()
        ww[:, :left - 1] = False
        ww[:, right:] = False
        window_rows = []
        for i in range(len(y)):
            valid = ww[i]
            if not valid.any():
                continue
            e = native_p[i, valid] - native_y[i, valid]
            bias = float(e.mean())
            row = {'window': window, 'domain': str(d[i]), 'points': int(valid.sum()),
                'MAPE': float(100 * np.mean(np.abs(e) / native_y[i, valid])),
                'MAE': float(np.abs(e).mean()), 'RMSE': float(np.sqrt(np.square(e).mean())),
                'signed_bias': bias, 'level_MSE': bias * bias,
                'centered_MSE': float(np.square(e - bias).mean())}
            if ids is not None:
                row['battery_id'] = str(ids[i])
            window_rows.append(row)
        sources = {}
        for source in sorted(set(r['domain'] for r in window_rows)):
            rr = [r for r in window_rows if r['domain'] == source]
            sources[source] = {'cells': len(rr), 'points': sum(r['points'] for r in rr),
                **{key: float(np.mean([r[key] for r in rr])) for key in
                ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')}}
        aggregates[window] = {'cells': len(window_rows), 'points': sum(r['points'] for r in window_rows),
            'sources': sources, 'source_count': len(sources),
            'point_MAPE': float(sum(r['MAPE'] * r['points'] for r in window_rows) /
                sum(r['points'] for r in window_rows)) if window_rows else None,
            **{key: float(np.mean([v[key] for v in sources.values()])) if sources else None
                for key in ('MAPE', 'MAE', 'RMSE', 'signed_bias', 'level_MSE', 'centered_MSE')}}
        rows.extend(window_rows)
    require(aggregates['full']['cells'] == len(y), 'EVERY_FROZEN_CELL_NEEDS_FUTURE_SCORING_SUPPORT')
    return aggregates, rows

