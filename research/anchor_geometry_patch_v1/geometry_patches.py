"""Local retained-voxel XYZ neighborhoods, not an on-air summary or descriptor."""
import hashlib
import numpy as np

RADIUS_M = 3.2  # Four original 0.8m BEV cells; capture coverage, not a match gate.


def retained_points(features, counts, coords, agent, voxel_size, bounds):
    f, n, c = map(np.asarray, (features, counts, coords))
    voxel = np.asarray(voxel_size, dtype=float); bounds = np.asarray(bounds, dtype=float)
    if f.ndim != 3 or f.shape[2] < 3 or n.shape != (len(f),) or c.shape != (len(f), 4): raise ValueError('Invalid voxel arrays')
    if n.dtype.kind not in 'iu' or c.dtype.kind not in 'iu' or np.any((n < 0) | (n > f.shape[1])): raise ValueError('Invalid counts/coords')
    if voxel.shape != (3,) or bounds.shape != (6,) or np.any(voxel <= 0): raise ValueError('Invalid grid')
    rows, slots = np.where((c[:, 0] == agent)[:, None] & (np.arange(f.shape[1])[None, :] < n[:, None]))
    xyz = f[rows, slots, :3].copy()
    if not np.isfinite(xyz).all(): raise ValueError('Nonfinite retained XYZ')
    lower = bounds[:3] + c[rows][:, [3, 2, 1]] * voxel
    if np.any(xyz < lower - 1e-3) or np.any(xyz > lower + voxel + 1e-3): raise ValueError('Local XYZ/voxel grid differs')
    return xyz, rows.astype(np.int64), slots.astype(np.int64)


def make_patches(xyz, voxel_rows, point_slots, anchor_xy, supported_indices, descriptors, *, radius=RADIUS_M):
    xyz, anchor_xy, desc = map(np.asarray, (xyz, anchor_xy, descriptors))
    keep = np.asarray(supported_indices)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or anchor_xy.ndim != 2 or anchor_xy.shape[1] != 2 or desc.shape != (len(anchor_xy), 16): raise ValueError('Invalid point/anchor arrays')
    if any(not np.isfinite(x).all() for x in (xyz, anchor_xy, desc)): raise ValueError('Nonfinite geometry')
    if len(voxel_rows) != len(xyz) or len(point_slots) != len(xyz): raise ValueError('Point provenance differs')
    if keep.ndim != 1 or keep.dtype.kind not in 'iu' or len(np.unique(keep)) != len(keep) or np.any((keep < 0) | (keep >= len(anchor_xy))): raise ValueError('Invalid supported indices')
    if not np.isfinite(radius) or radius <= 0: raise ValueError('Invalid capture radius')
    memberships = [np.flatnonzero(np.sum((xyz[:, :2] - xy) ** 2, axis=1) <= radius ** 2) for xy in anchor_xy]
    union = np.unique(np.concatenate(memberships)) if memberships else np.empty(0, dtype=np.int64)
    indptr = np.concatenate([[0], np.cumsum([len(m) for m in memberships])]).astype(np.int64)
    indices = np.concatenate([np.searchsorted(union, m) for m in memberships]).astype(np.int64) if memberships else np.empty(0, dtype=np.int64)
    return dict(xyz=xyz[union].copy(), voxel_rows=np.asarray(voxel_rows)[union].copy(), point_slots=np.asarray(point_slots)[union].copy(),
        anchor_xy=anchor_xy.copy(), semantic_descriptors=desc.copy(), supported_indices=keep.copy(),
        patch_indptr=indptr, patch_indices=indices, radius_m=np.array(radius, dtype=np.float64),
        original_retained_point_count=np.array(len(xyz), dtype=np.int64))


def array_digest(arrays):
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        a = np.ascontiguousarray(value)
        h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()
