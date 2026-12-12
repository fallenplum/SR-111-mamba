"""Input transforms. Fit both scalers using only source training cells."""
import numpy as np
SCALER_ARITHMETIC = "FP64 pooled population moments"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signal_statistics(raw, mask):
    """Three channel totals pooled across records, phases and supported points."""
    a, m = np.asarray(raw), np.asarray(mask)
    require(a.shape[-1] == 3 and a.shape[:-1] == m.shape and m.dtype == np.bool_, "SIGNAL_STATS_GEOMETRY")
    require(np.isfinite(a[m]).all(), "NONFINITE_OBSERVED_SIGNAL")
    safe = np.where(m[..., None], a, 0.).astype(np.float64)
    axes = tuple(range(safe.ndim - 1))
    observed = a[m].astype(np.float64)
    require(len(observed) > 0, "NO_OBSERVED_PREFIX_SIGNAL")
    mean = observed.mean(0)
    return {"count": [len(observed)] * 3, "sum": safe.sum(axes).tolist(),
            "square": np.square(safe).sum(axes).tolist(), "mean": mean.tolist(),
            "M2": np.square(observed - mean).sum(0).tolist(),
            "minimum": observed.min(0).tolist(), "maximum": observed.max(0).tolist()}


def scaler_from_statistics(statistics):
    require(bool(statistics), "SOURCE_TRAIN_SCALER_REQUIRES_ROWS")
    count = np.sum([r["count"] for r in statistics], axis=0, dtype=np.int64)
    require(count.shape == (3,) and bool((count > 0).all()), "NO_TRAIN_SUPPORT_FOR_CHANNEL")
    pooled_n = np.zeros(3, np.float64)
    mean, M2 = np.zeros(3, np.float64), np.zeros(3, np.float64)
    for row in statistics:
        n = np.asarray(row["count"], np.float64)
        shift = np.asarray(row["mean"], np.float64) - mean
        joined = pooled_n + n
        M2 += np.asarray(row["M2"], np.float64) + shift * shift * pooled_n * n / joined
        mean += shift * n / joined
        pooled_n = joined
    variance = np.maximum(M2 / pooled_n, 0.)
    minimum = np.min([r["minimum"] for r in statistics], axis=0)
    maximum = np.max([r["maximum"] for r in statistics], axis=0)
    zero = minimum == maximum
    scale = np.sqrt(variance)
    scale[zero] = 1.
    require(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all(), "NONFINITE_TRAIN_SCALER")
    return {"schema": "CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1", "fit_role": "source_train_only",
            "fit_axes": ["battery", "provided_record", "phase", "storage_point"],
            "count": count.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "zero_variance_channels": np.flatnonzero(zero).tolist(), "zero_variance_scale": 1.,
            "point_index_specific": False, "nominal_capacity_normalization": False,
            "arithmetic": SCALER_ARITHMETIC}


def standardize(raw, mask, scaler):
    require(scaler["schema"] == "CHANNEL_POOLED_SOURCE_TRAIN_AFFINE_V1" and
              scaler["fit_role"] == "source_train_only", "SOURCE_TRAIN_ONLY_SCALER_REQUIRED")
    a, m = np.asarray(raw), np.asarray(mask)
    require(a.shape[-1] == 3 and a.shape[:-1] == m.shape and m.dtype == np.bool_, "SIGNAL_SCALER_GEOMETRY")
    require(np.isfinite(a[m]).all(), "NONFINITE_OBSERVED_SIGNAL")
    mean, scale = np.asarray(scaler["mean"], np.float64), np.asarray(scaler["scale"], np.float64)
    require(mean.shape == scale.shape == (3,) and np.isfinite(mean).all() and
              np.isfinite(scale).all() and (scale > 0).all(), "INVALID_TRAIN_SCALER")
    safe = np.where(m[..., None], a, 0.)
    return np.where(m[..., None], (safe - mean) / scale, 0.).astype(np.float32)


def reference_scale(physical, mask):
    """Use only the first twenty provided slots, with the registered phase priority."""
    assert physical.shape == (100, 2, 150, 3) and mask.shape == (100, 2, 150)
    spans = [[], []]
    for phase in (0, 1):
        for record in range(20):
            values = physical[record, phase, :, 2][mask[record, phase]].astype(np.float64)
            if len(values) < 10 or not np.isfinite(values).all():
                continue
            low, high = np.quantile(values, [.05, .95], method='linear')
            span = float(high - low)
            if np.isfinite(span) and span > 1e-8:
                spans[phase].append(span)
    phase = 0 if len(spans[0]) >= 3 else 1
    if len(spans[phase]) < 3:
        return dict(valid=False, scale=0., phase=-1, support=[len(v) for v in spans])
    return dict(valid=True, scale=float(np.median(np.asarray(spans[phase], np.float64))),
                phase=phase, support=[len(v) for v in spans])


def construct_views(physical, mask, original_scaler, reference_scaler):
    """Physical arrays may have a batch axis; both views return FP32."""
    physical, mask = np.asarray(physical), np.asarray(mask)
    single = physical.ndim == 4
    if single:
        physical, mask = physical[None], mask[None]
    assert physical.shape[1:] == (100, 2, 150, 3) and mask.shape == physical.shape[:-1]
    assert mask.dtype == np.bool_ and np.isfinite(physical[mask]).all()
    R = standardize(physical, mask, original_scaler)
    N = R.copy()
    records = []
    mu = np.asarray(reference_scaler['mean'], dtype=np.float64)
    sigma = np.asarray(reference_scaler['scale'], dtype=np.float64)
    for i in range(len(physical)):
        info = reference_scale(physical[i], mask[i])
        records.append(info)
        if info['valid']:
            safe = np.where(mask[i, ..., None], physical[i], 0.).astype(np.float64)
            quotient = safe[..., 1:3] / info['scale']
            N[i, ..., 1:3] = np.where(mask[i, ..., None], (quotient - mu[1:3]) / sigma[1:3], 0.).astype(np.float32)
    np.testing.assert_array_equal(N[..., 0], R[..., 0])
    assert np.isfinite(N[mask]).all()
    return (R[0], N[0], records[0]) if single else (R, N, records)



def fit_scalers(training_cells):
    raw, normalized = [], []
    for x, m in training_cells:
        raw.append(signal_statistics(x, m))
        info = reference_scale(x, m)
        if info['valid']:
            v = np.where(m[..., None], x, 0.).astype(np.float64)
            v[..., 1:] /= info['scale']
            normalized.append(signal_statistics(v, m))
    return scaler_from_statistics(raw), scaler_from_statistics(normalized)
