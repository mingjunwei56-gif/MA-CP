"""Fixed local shape fingerprint and an auxiliary application-message codec."""
import hashlib
from pathlib import Path
import sys
import numpy as np

PILOT = Path(__file__).resolve().parents[2] / 'anchor_summary_v1'
sys.path.insert(0, str(PILOT))
from anchors import _pack, _unpack
import registration

SETTINGS = dict(radius_m=3.2, radial_bins=4, height_boundaries_m=[-.4, 0., .4], min_points=16,
    semantic_cost_weight=.5, shape_cost_weight=.5, probability_quantization=255,
    representation='radial4-height4-medianZ-v1', parameter_search=False)


def descriptors(patch):
    xy = patch['anchor_xy']; xyz = patch['xyz']; ptr = patch['patch_indptr']; indices = patch['patch_indices']
    probability = np.zeros((len(xy), 16), dtype=float); valid = np.zeros(len(xy), dtype=bool)
    for i in range(len(xy)):
        points = xyz[indices[ptr[i]:ptr[i+1]]]
        if len(points) < SETTINGS['min_points']: continue
        radial = np.linalg.norm(points[:, :2] - xy[i], axis=1)
        if np.any(radial > SETTINGS['radius_m'] + 1e-6): raise ValueError('Patch exceeds fixed radius')
        rbin = np.minimum((radial / SETTINGS['radius_m'] * 4).astype(int), 3)
        zbin = np.searchsorted(SETTINGS['height_boundaries_m'], points[:, 2] - np.median(points[:, 2]), side='right')
        histogram = np.bincount(rbin * 4 + zbin, minlength=16).astype(float)
        probability[i] = histogram / histogram.sum(); valid[i] = True
    keep = patch['supported_indices']
    return probability[keep], valid[keep]


def metadata(summary, mode, count):
    return dict(summary_sha256=hashlib.sha256(summary).hexdigest(), mode=mode, count=count,
        representation=SETTINGS['representation'], min_points=SETTINGS['min_points'], radius_m=SETTINGS['radius_m'],
        radial_bins=4, height_boundaries_m=SETTINGS['height_boundaries_m'], descriptor_dim=16,
        probability_quantization=255, anchor_order='original_AS01_supported_order')


def encode_aux(summary, probability, valid, mode):
    p = np.asarray(probability, dtype=float); valid = np.asarray(valid, dtype=bool)
    if mode not in ('support', 'shape') or p.shape != (len(valid), 16) or len(valid) > 128 or not np.isfinite(p).all() or np.any(p < 0): raise ValueError('Invalid shape message')
    if np.any(p[~valid] != 0) or (valid.any() and not np.allclose(p[valid].sum(axis=1), 1.)): raise ValueError('Invalid probability/support')
    payload = valid.astype('u1').tobytes()
    if mode == 'shape': payload += np.rint(p * 255).astype('u1').tobytes()
    return _pack(b'GS01', metadata(summary, mode, len(valid)), payload)


def decode_aux(blob, summary, mode, count):
    meta, payload = _unpack(blob, b'GS01')
    if meta != metadata(summary, mode, count) or len(payload) != count * (17 if mode == 'shape' else 1): raise ValueError('Shape dependency/spec differs')
    flags = np.frombuffer(payload[:count], dtype='u1')
    if np.any(flags > 1): raise ValueError('Invalid support flags')
    valid = flags.astype(bool)
    if mode == 'support': return None, valid
    p = np.frombuffer(payload[count:], dtype='u1').reshape(count, 16).astype(float)
    if np.any(p[~valid] != 0) or np.any(p[valid].sum(axis=1) <= 0): raise ValueError('Invalid quantized shape')
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1.)
    return p, valid


def choose(cost, cfg):
    if min(cost.shape) < 2: return np.empty((0, 2), dtype=int)
    j = np.argmin(cost, axis=1); i = np.argmin(cost, axis=0); ordered = np.sort(cost, axis=1)
    best, second = ordered[:, 0], ordered[:, 1]
    valid = np.isfinite(best) & ((~np.isfinite(second)) | (best < cfg['ratio'] * second))
    ids = np.flatnonzero(valid & (i[j] == np.arange(len(j))))
    return np.stack([ids, j[ids]], axis=1)


def matches(sx, sd, tx, td, initial, source_probability, target_probability, source_valid, target_valid, mode):
    cfg = registration.SETTINGS
    if mode == 'original': return registration.mutual_matches(sx, sd, tx, td, initial, cfg)
    if mode not in ('support', 'shape'): raise ValueError('Unknown matching mode')
    spatial = np.linalg.norm(registration.project(sx, initial)[:, None, :] - tx[None, :, :], axis=2)
    semantic = np.linalg.norm(sd[:, None, :] - td[None, :, :], axis=2)
    allowed = (spatial <= cfg['spatial_gate_m']) & (semantic <= cfg['descriptor_gate']) & source_valid[:, None] & target_valid[None, :]
    cost = semantic
    if mode == 'shape':
        # Hellinger distance in [0,1], separate from the original semantic gate.
        shape = np.linalg.norm(np.sqrt(source_probability)[:, None, :] - np.sqrt(target_probability)[None, :, :], axis=2) / np.sqrt(2.)
        cost = .5 * semantic + .5 * shape
    return choose(np.where(allowed, cost, np.inf), cfg)


def register_fixed(sx, sd, tx, td, initial, sp, tp, sv, tv, mode, seed):
    from types import FunctionType
    found = matches(sx, sd, tx, td, initial, sp, tp, sv, tv, mode)
    if mode == 'original': return registration.register(sx, sd, tx, td, initial, seed=seed)[1], found
    # Run the exact original register bytecode with only its matching callback replaced.
    # Original module globals and source files remain untouched.
    namespace = dict(registration.register.__globals__)
    namespace['mutual_matches'] = lambda *unused: found.copy()
    function = FunctionType(registration.register.__code__, namespace, 'fixed_shape_match_register')
    function.__kwdefaults__ = registration.register.__kwdefaults__
    return function(sx, sd, tx, td, initial, seed=seed)[1], found
