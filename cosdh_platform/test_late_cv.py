"""CPU geometry/causality checks; no dataset, weights or upstream changes."""
import sys
import types
import unittest
import numpy as np
import torch
from constant_velocity import ConstantVelocity
from late_cv import LateConstantVelocity


class MotionTests(unittest.TestCase):
    def test_history_translation_reset_and_gap(self):
        tracker = ConstantVelocity(2)
        tracker.reset_scene(0)
        move, matched, _ = tracker.update('a', 0, 1, [[0, 0]])
        self.assertFalse(matched.any())
        move, matched, _ = tracker.update('a', 1, 3, [[1, 0]])
        np.testing.assert_array_equal(move, [[2, 0]])
        move, _, _ = tracker.update('a', 2, 3, [[2, 0]])
        np.testing.assert_array_equal(move, [[1, 0]])  # Not based on extrapolated x=3.
        move, matched, _ = tracker.update('a', 4, 5, [[4, 0]])
        self.assertFalse(matched.any())
        tracker.reset_scene(1)
        _, matched, _ = tracker.update('a', 0, 1, [[5, 0]])
        self.assertFalse(matched.any())
        with self.assertRaises(ValueError):
            tracker.update('a', 2, 1, [[0, 0]])

    def test_unmatched_ambiguous_and_sender_separation(self):
        tracker = ConstantVelocity(2)
        tracker.update('a', 0, 1, [[-1, 0], [1, 0]])
        _, matched, _ = tracker.update('a', 1, 2, [[0, 0], [20, 0]])
        self.assertFalse(matched.any())
        _, matched, _ = tracker.update('b', 2, 3, [[0, 0]])
        self.assertFalse(matched.any())

    def test_projection_integration_and_restoration(self):
        from unittest.mock import patch
        box_module = types.ModuleType('opencood.utils.box_utils')
        def project(boxes, matrix):
            return boxes @ matrix[:3, :3].T + matrix[:3, 3]
        box_module.project_box3d = project
        box_module.nms_rotated = lambda boxes, scores, threshold: np.arange(len(boxes))
        transform = types.ModuleType('opencood.utils.transformation_utils')
        def pose_matrix(pose):
            yaw = np.deg2rad(pose[4]); c, s = np.cos(yaw), np.sin(yaw)
            result = np.eye(4)
            result[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            result[:3, 3] = pose[:3]
            return result
        transform.x_to_world = pose_matrix
        utils = types.ModuleType('opencood.utils'); utils.box_utils = box_module
        modules = {'opencood': types.ModuleType('opencood'), 'opencood.utils': utils,
                   'opencood.utils.box_utils': box_module,
                   'opencood.utils.transformation_utils': transform}
        class Processor:
            params = {'nms_thresh': .15, 'target_args': {'score_threshold': .2}}
            def post_process(self, batch, outputs):
                return torch.cat([box_module.project_box3d(v['boxes'], v['transformation_matrix']) for v in batch.values()])
        class Dataset:
            confidence_beta = .9
            confidence_threshold = .3
            def __init__(self): self.post_processor = Processor()
            def post_process(self, batch, outputs):
                return self.post_processor.post_process(batch, outputs), torch.ones(2), 'unchanged_gt'
        def batch(world_x, sender_x, ego_x):
            # Sender rotated 90 degrees; local y becomes world -x.
            pose = np.array([sender_x, 0, 0, 0, 90, 0], dtype=float)
            world = pose_matrix(pose)
            local = (np.array([world_x, 0, 0])-world[:3, 3]) @ world[:3, :3]
            matrix = torch.tensor(world, dtype=torch.float32)
            matrix[0, 3] -= ego_x
            ego = {'boxes': torch.zeros(1, 8, 3), 'transformation_matrix': torch.eye(4)}
            remote = {'boxes': torch.tensor(np.tile(local, (1, 8, 1)), dtype=torch.float32),
                      'transformation_matrix': matrix, 'cav_id_list': ['a'],
                      'lidar_pose': torch.tensor(pose[None])}
            return {'ego': ego, 'a': remote}
        model = lambda _: {'cls_preds': torch.ones(1, 1, 1, 1)}
        with patch.dict(sys.modules, modules):
            dataset = Dataset()
            adapter = LateConstantVelocity('constant_velocity', 2)
            adapter.begin_frame(0, 0, 1, 1)
            adapter.infer(batch(10, 0, 0), model, dataset)
            adapter.begin_frame(1, 0, 2, 1)
            result = adapter.infer(batch(11, 3, 5), model, dataset)
            np.testing.assert_allclose(result['pred_box_tensor'][1].mean(0), [7, 0, 0], atol=1e-6)
            self.assertEqual(result['gt_box_tensor'], 'unchanged_gt')
            self.assertIs(box_module.project_box3d, project)
            # Static world object must not acquire sender/ego motion as velocity.
            adapter.begin_frame(2, 0, 3, 1)
            result = adapter.infer(batch(11, 4, 6), model, dataset)
            np.testing.assert_allclose(result['pred_box_tensor'][1].mean(0), [5, 0, 0], atol=1e-6)
            for mode, delay in [('identity', 1), ('constant_velocity', 0)]:
                adapter = LateConstantVelocity(mode, 2)
                for frame in range(2):
                    adapter.begin_frame(frame, 0, frame+delay, delay)
                    current = batch(10+frame, frame, 2)
                    expected = dataset.post_process(current, {})[0]
                    actual = adapter.infer(current, model, dataset)['pred_box_tensor']
                    self.assertTrue(torch.equal(expected, actual))


if __name__ == '__main__':
    unittest.main()
