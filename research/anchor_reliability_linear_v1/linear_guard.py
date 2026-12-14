"""Fixed two-output ridge baseline; observable features only at prediction."""
from collections import Counter
import numpy as np

SETTINGS = dict(ridge_lambda=1., gain_threshold_xy_m=0., gain_threshold_yaw_deg=0.,
    weighting='equal total weight per fit scene', missing='fit-only median plus indicators',
    action='only tighten original gate; accept iff BOTH predicted gains > 0', hyperparameter_search=False)


def raw_features(features, names):
    if set(features) != set(names): raise ValueError('Observable whitelist differs')
    values = [features[n] for n in names]
    if any(v is not None and (type(v) not in (int, float) or not np.isfinite(v)) for v in values):
        raise ValueError('Only finite numeric/null observables are accepted')
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def fit_model(rows, names):
    if any(r['metadata']['role'] != 'fit' for r in rows): raise ValueError('Fit scenes ONLY')
    eligible = [r for r in rows if r['labels']['candidate_outcome'] is not None]
    scenes = [r['metadata']['scene_id'] for r in eligible]
    if len(set(scenes)) < 2: raise ValueError('At least two fit scenes required')
    raw = np.stack([raw_features(r['features'], names) for r in eligible]); missing = np.isnan(raw)
    medians = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in raw.T])
    x = np.concatenate([np.where(missing, medians, raw), missing.astype(float)], axis=1)
    count = Counter(scenes); w = np.array([1. / count[s] for s in scenes]); w /= w.sum()
    mean = w @ x; scale = np.sqrt(w @ (x - mean) ** 2); active = scale > 1e-12
    z = (x[:, active] - mean[active]) / scale[active]
    y = np.array([[r['labels']['candidate_outcome'][k] for k in ('xy_gain_m', 'yaw_gain_deg')] for r in eligible])
    intercept = w @ y
    # Separate least-squares heads; never add XY and yaw to make a utility label.
    a = z.T @ (w[:, None] * z) + SETTINGS['ridge_lambda'] * np.eye(z.shape[1])
    coef = np.linalg.solve(a, z.T @ (w[:, None] * (y - intercept)))
    return dict(feature_names=list(names), medians=medians.tolist(), mean=mean.tolist(), scale=scale.tolist(),
        active_columns=np.flatnonzero(active).tolist(), coefficients=coef.tolist(), intercept=intercept.tolist(),
        fit_sample_ids=[r['sample_id'] for r in eligible], fit_scenes=sorted(set(scenes)), settings=SETTINGS,
        prediction_scope='Expected geometric gain proxy, not probability or detection-task utility.')


def predict(model, features):
    raw = raw_features(features, model['feature_names']); miss = np.isnan(raw)
    x = np.concatenate([np.where(miss, model['medians'], raw), miss.astype(float)])
    active = np.asarray(model['active_columns'], dtype=int)
    z = (x[active] - np.asarray(model['mean'])[active]) / np.asarray(model['scale'])[active]
    coef = np.asarray(model['coefficients'], dtype=float).reshape(len(active), 2)
    gains = np.asarray(model['intercept']) + z @ coef
    accepted = bool(features['candidate_eligible'] and features['original_gate_accepted'] and (gains > 0).all())
    return dict(predicted_xy_gain_m=float(gains[0]), predicted_yaw_gain_deg=float(gains[1]), accepted=accepted)
