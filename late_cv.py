"""Isolated pre-fusion late-box XY extrapolation; upstream files untouched.

Per-sender NMS representatives estimate motion. Nearby pre-NMS candidates inherit
the representative's translation; original global NMS/filtering still runs.
Scoped projection interception requires sequential, single-process evaluation.
"""
from collections import OrderedDict
from unittest.mock import patch
import numpy as np
import torch
from constant_velocity import ConstantVelocity


class LateConstantVelocity:
    def __init__(self, mode, match_distance_m):
        assert mode in ('identity', 'constant_velocity')
        self.mode = mode
        self.tracker = ConstantVelocity(match_distance_m)
        self.audit = []
        self.frame = None
        self.scene = None
        self.source = None

    def begin_frame(self, frame, scene, scene_frame, delay):
        if self.frame is not None and frame != self.frame + 1:
            raise ValueError('Sequential evaluation required')
        self.frame, self.scene = frame, scene
        self.source = scene_frame - delay
        self.target = scene_frame
        self.tracker.reset_scene(scene)

    def infer(self, batch, model, dataset):
        from opencood.utils import box_utils
        from opencood.utils.transformation_utils import x_to_world
        outputs = OrderedDict()
        for cav, content in batch.items():
            content['_ego_flag'] = cav == 'ego'
            outputs[cav] = model(content)
        original_project = box_utils.project_box3d
        matrices = {id(content['transformation_matrix']): cav for cav, content in batch.items()}
        visited = set()

        def project(boxes, matrix):
            cav = matrices.get(id(matrix))
            if cav is None or cav == 'ego':
                return original_project(boxes, matrix)
            if cav in visited:
                raise RuntimeError('Unexpected repeated sender projection')
            visited.add(cav)
            if self.source < 0:
                raise RuntimeError('Remote observation during ego-only warmup')
            content = batch[cav]
            assert str(content['cav_id_list'][0]) == str(cav), 'Sender pose ordering changed'
            prediction = outputs[cav]
            assert 'iou_preds' not in prediction, 'IoU score head requires separate handling'
            logits = prediction.get('psm', prediction.get('cls_preds'))
            prob = torch.sigmoid(logits.permute(0, 2, 3, 1))
            prob = prob.clone()
            prob[prob < dataset.confidence_threshold] = 0
            prob *= dataset.confidence_beta
            scores = prob.reshape(-1)
            scores = scores[scores > dataset.post_processor.params['target_args']['score_threshold']]
            assert len(scores) == len(boxes), 'Candidate/score mapping changed'
            keep = box_utils.nms_rotated(boxes, scores, dataset.post_processor.params['nms_thresh'])
            raw = boxes.detach().cpu().numpy().astype(np.float64)
            pose = content['lidar_pose'][0].detach().cpu().numpy()
            world = np.asarray(x_to_world(pose), dtype=np.float64)
            centers = raw.mean(axis=1)
            centers_world = centers @ world[:3, :3].T + world[:3, 3]
            representative = centers_world[keep, :2]
            movement, matched, reason = self.tracker.update(cav, self.source, self.target, representative)
            candidate_move = np.zeros((len(raw), 3), dtype=np.float64)
            inherited = np.zeros(len(raw), dtype=bool)
            if len(representative):
                distances = np.linalg.norm(centers_world[:, None, :2] - representative[None], axis=2)
                assignment = distances.argmin(axis=1)
                inherited = matched[assignment] & (distances[np.arange(len(raw)), assignment] <= self.tracker.gate)
                candidate_move[inherited, :2] = movement[assignment[inherited]]
            # Move vectors world -> sender coordinates (translation-free rotation).
            local_move = candidate_move @ world[:3, :3]
            changed = self.mode == 'constant_velocity' and np.any(local_move != 0)
            adjusted = boxes + torch.as_tensor(local_move[:, None, :], device=boxes.device, dtype=boxes.dtype) if changed else boxes
            self.audit.append(dict(frame=self.frame, scenario_index=self.scene, sender=str(cav),
                                   source_frame=self.source, target_frame=self.target,
                                   candidates=len(raw), representatives=len(keep),
                                   matched_representatives=int(matched.sum()),
                                   shifted_candidates=int(np.count_nonzero(np.linalg.norm(candidate_move, axis=1) > 0)) if self.mode == 'constant_velocity' else 0,
                                   max_shift_m=float(np.linalg.norm(candidate_move, axis=1).max()) if len(raw) and self.mode == 'constant_velocity' else 0,
                                   association_reason=reason, mode=self.mode))
            return original_project(adjusted, matrix)

        # Narrow scope: prediction postprocessing only, not GT construction.
        processor = dataset.post_processor
        original_post = processor.post_process

        def post(*args, **kwargs):
            with patch.object(box_utils, 'project_box3d', project):
                return original_post(*args, **kwargs)

        with patch.object(processor, 'post_process', post):
            pred, score, gt = dataset.post_process(batch, outputs)
        # Empty / out-of-range messages cannot provide history next time.
        for cav in batch:
            if cav != 'ego' and cav not in visited:
                self.tracker.history.pop(str(cav), None)
        return dict(pred_box_tensor=pred, pred_score=score, gt_box_tensor=gt)
