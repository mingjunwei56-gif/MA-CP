"""Causal two-observation XY extrapolation in a common world frame.

Times are sampling-frame indices, not seconds. No labels or GT identities enter.
"""
import numpy as np


class ConstantVelocity:
    def __init__(self, match_distance_m):
        if not np.isfinite(match_distance_m) or match_distance_m <= 0:
            raise ValueError('Association distance must be positive and finite')
        self.gate = float(match_distance_m)
        self.scene = None
        self.history = {}

    def reset_scene(self, scene):
        if scene != self.scene:
            self.history.clear()
            self.scene = scene

    def update(self, agent, source_frame, target_frame, centers):
        centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(centers).all() or source_frame > target_frame:
            raise ValueError('Invalid centers or future observation')
        displacement = np.zeros_like(centers)
        matched = np.zeros(len(centers), dtype=bool)
        previous = self.history.get(str(agent))
        reason = 'no_consecutive_history'
        if previous is not None:
            old_frame, old = previous
            if source_frame <= old_frame:
                raise ValueError('Observations must advance strictly')
            if source_frame == old_frame + 1 and len(old) and len(centers):
                distance = np.linalg.norm(centers[:, None] - old[None], axis=2)
                nearest_old = distance.argmin(axis=1)
                nearest_new = distance.argmin(axis=0)
                for i, j in enumerate(nearest_old):
                    # Reject ambiguous ties rather than invent target identities.
                    unique_new = np.count_nonzero(np.isclose(distance[i], distance[i, j], atol=1e-8, rtol=0)) == 1
                    unique_old = np.count_nonzero(np.isclose(distance[:, j], distance[i, j], atol=1e-8, rtol=0)) == 1
                    if nearest_new[j] == i and distance[i, j] <= self.gate and unique_new and unique_old:
                        displacement[i] = (centers[i] - old[j]) * (target_frame - source_frame) / (source_frame - old_frame)
                        matched[i] = True
                reason = 'mutual_nearest_centers'
        # Store actual received observation, NEVER the extrapolated prediction.
        self.history[str(agent)] = (int(source_frame), centers.copy())
        return displacement, matched, reason
