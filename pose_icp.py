"""Planar point-to-point ICP baseline; no GT poses, labels or noise values.

Inputs are XY points already coarsely aligned using the available pose estimate.
Returns a LEFT correction: corrected_source = source @ R.T + t.
The caller must account for access to remote points as extra communication.
"""
import numpy as np


def nearest(source, target, block=256):
    indices, distance = [], []
    for start in range(0, len(source), block):
        delta = source[start:start+block, None] - target[None]
        squared = np.sum(delta * delta, axis=2)
        idx = squared.argmin(axis=1)
        indices.append(idx)
        distance.append(squared[np.arange(len(idx)), idx])
    return np.concatenate(indices), np.concatenate(distance)


def planar_icp(source_xy, target_xy, *, correspondence_m, min_pairs,
               min_overlap, max_translation_m, max_yaw_deg, max_iterations=40):
    source = np.asarray(source_xy, dtype=np.float64)
    target = np.asarray(target_xy, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1:] != (2,) or target.shape[1:] != (2,):
        raise ValueError('Inputs must be Nx2 and Mx2 XY points')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Non-finite points')
    if (not all(np.isfinite(v) for v in (correspondence_m, min_overlap, max_translation_m, max_yaw_deg))
            or correspondence_m <= 0 or min_pairs < 3 or not 0 < min_overlap <= 1
            or max_translation_m <= 0 or max_yaw_deg <= 0 or max_iterations < 1):
        raise ValueError('Invalid explicit registration settings')
    correction = np.eye(3)
    report = dict(accepted=False, reason='insufficient_points', iterations=0,
                  source_points=len(source), target_points=len(target))

    def finish(reason, accepted=False):
        report.update(reason=reason, accepted=accepted,
                      proposed_translation_m=float(np.linalg.norm(correction[:2, 2])),
                      proposed_yaw_deg=float(np.rad2deg(np.arctan2(correction[1, 0], correction[0, 0]))))
        return (correction.copy() if accepted else np.eye(3)), report

    if min(len(source), len(target)) < min_pairs:
        return finish('insufficient_points')
    gate2 = correspondence_m ** 2
    moving = source.copy()
    idx, d2 = nearest(moving, target)
    initial_cost = float(np.minimum(d2, gate2).mean())
    report['initial_clipped_mse_m2'] = initial_cost
    initial_support = float(np.mean(d2 <= gate2))
    report['initial_overlap'] = initial_support
    previous_cost = initial_cost
    for iteration in range(max_iterations):
        support = d2 <= gate2
        if support.sum() < min_pairs or support.mean() < min_overlap:
            return finish('insufficient_overlap')
        a, b = moving[support], target[idx[support]]
        ac, bc = a.mean(axis=0), b.mean(axis=0)
        centered = a-ac
        # Reject geometrically rank-deficient point support, not just low RMSE.
        eigen = np.linalg.eigvalsh(centered.T @ centered)
        if eigen[-1] <= 1e-12 or eigen[0] <= 1e-6 * eigen[-1]:
            return finish('degenerate_geometry')
        u, _, vt = np.linalg.svd(centered.T @ (b-bc))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        translation = bc - rotation @ ac
        step = np.eye(3)
        step[:2, :2], step[:2, 2] = rotation, translation
        proposed = moving @ rotation.T + translation
        next_idx, next_d2 = nearest(proposed, target)
        cost = float(np.minimum(next_d2, gate2).mean())
        if cost > previous_cost + 1e-12:
            break
        correction = step @ correction
        moving, idx, d2 = proposed, next_idx, next_d2
        report['iterations'] = iteration + 1
        improvement = previous_cost - cost
        previous_cost = cost
        if improvement <= 1e-12:
            break
    report.update(final_clipped_mse_m2=previous_cost,
                  final_overlap=float(np.mean(d2 <= gate2)),
                  final_pairs=int(np.count_nonzero(d2 <= gate2)))
    if report['final_pairs'] < min_pairs or report['final_overlap'] < min_overlap:
        return finish('insufficient_final_overlap')
    if np.linalg.norm(correction[:2, 2]) > max_translation_m or abs(np.rad2deg(np.arctan2(correction[1, 0], correction[0, 0]))) > max_yaw_deg:
        return finish('correction_limit_exceeded')
    if initial_cost <= 1e-12:
        # Exact alignment must remain bitwise identity rather than adding SVD noise.
        correction = np.eye(3)
        return finish('already_aligned', accepted=True)
    if previous_cost >= initial_cost - 1e-12:
        return finish('no_fit_improvement')
    return finish('fit_improved', accepted=True)
