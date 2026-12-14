from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from geometry_patches import retained_points, make_patches, array_digest
from capture import Observer, compare_archive, instrument_api


def voxels():
    f = np.zeros((3, 4, 4), dtype=np.float32)
    f[0, 0, :3] = [.1, .1, .1]; f[0, 1, :3] = [.2, .2, .2]; f[0, 2:, :3] = 999  # Padding must never be captured.
    f[1, 0, :3] = [1.2, .2, .2]; f[2, 0, :3] = [.3, .3, .3]
    return f, np.array([2, 1, 1], dtype=np.int32), np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=np.int32)


def proposals():
    xy = np.array([[.1, .1], [1.1, .1], [100., 100.]])
    desc = np.arange(48, dtype=float).reshape(3, 16)
    supported = dict(base_indices=np.array([0, 1]), original_xy=xy[:2].copy(), descriptors=desc[:2].copy())
    return xy, desc, supported


class PatchTests(unittest.TestCase):
    def test_observer_wrapper_chain_preserves_original_returns(self):
        from types import SimpleNamespace as NS
        f, n, c = voxels(); xy, desc, supported = proposals(); features = np.ones((1, 64, 2, 2))
        class Tensor:
            def __init__(self, x): self.x = x
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.x
        batch = dict(ego=dict(cav_id_list=['A'], processed_lidar=dict(voxel_features=Tensor(f), voxel_num_points=Tensor(n), voxel_coords=Tensor(c))))
        class Dataset:
            def __init__(self, base, settings): self.pose = NS(position_std=0., yaw_std=0.)
            def __getitem__(self, index): return batch
        calls = []
        def extract(model, item): calls.append('extract'); self.assertIs(item, batch); return features
        def ground(*args): calls.append('ground'); return supported
        pilot, positions = NS(extract=extract), NS(ground=ground)
        factory = lambda: NS(DiagnosticDataset=Dataset, pilot=pilot, positions=positions)
        plan = dict(samples=[dict(official_source='train', dataset_index=7, scene_id='s', role='fit')], conditions=['clean', 'pose_mixture'])
        with ZipFile(BytesIO(), 'w') as z:
            obs = Observer(plan, z); restore = []; api = instrument_api(factory, obs, restore)
            dataset = api.DiagnosticDataset(NS(root_dir='train', params={'model': {'args': {'lidar_range': [0,0,0,4,4,4]}}}), {})
            for condition in plan['conditions']:
                dataset.pose.position_std = 0. if condition == 'clean' else .2
                self.assertIs(dataset[7], batch); self.assertIs(api.pilot.extract(NS(voxel_size=[1,1,1]), batch), features)
                self.assertIs(api.positions.ground(xy, desc, None, None, None), supported)
            obs.finish(plan); self.assertEqual(calls, ['extract', 'ground', 'extract', 'ground'])
            for module, name, value in restore: setattr(module, name, value)
            self.assertIs(pilot.extract, extract); self.assertIs(positions.ground, ground)

    def test_only_valid_local_points_not_padding_or_other_agent(self):
        f, n, c = voxels(); copy = f.copy()
        xyz, rows, slots = retained_points(f, n, c, 0, [1, 1, 1], [0, 0, 0, 4, 4, 4])
        self.assertEqual(xyz.shape, (3, 3)); self.assertEqual(rows.tolist(), [0, 0, 1]); self.assertEqual(slots.tolist(), [0, 1, 0])
        np.testing.assert_array_equal(f, copy)

    def test_grid_validation_and_invalid_counts(self):
        f, n, c = voxels(); f[0, 0, 0] = 20
        with self.assertRaisesRegex(ValueError, 'grid differs'): retained_points(f, n, c, 0, [1, 1, 1], [0, 0, 0, 4, 4, 4])
        n[0] = 6
        with self.assertRaisesRegex(ValueError, 'counts'): retained_points(f, n, c, 0, [1, 1, 1], [0, 0, 0, 4, 4, 4])

    def test_patch_csr_matches_direct_radius_and_empty_is_preserved(self):
        xyz = np.array([[0., 0., -2.], [1., 0., .2], [2., 0., 1.], [8., 8., 0.]])
        xy = np.array([[0., 0.], [1., 0.], [100., 100.]])
        p = make_patches(xyz, np.arange(4), np.zeros(4, dtype=int), xy, np.array([0]), np.zeros((3, 16)), radius=1.)
        self.assertEqual(len(p['xyz']), 3); self.assertEqual(p['patch_indptr'].tolist(), [0, 2, 5, 5])
        for i in range(len(xy)):
            selected = p['xyz'][p['patch_indices'][p['patch_indptr'][i]:p['patch_indptr'][i+1]]]
            expected = xyz[np.linalg.norm(xyz[:, :2] - xy[i], axis=1) <= 1.]
            np.testing.assert_array_equal(selected, expected)

    def test_digest_is_order_of_fields_independent_but_bit_sensitive(self):
        a = dict(x=np.array([1., 2.]), y=np.array([3], dtype=np.int32))
        self.assertEqual(array_digest(a), array_digest(dict(reversed(list(a.items())))))
        b = dict(a); b['x'] = np.array([1., 2.0001]); self.assertNotEqual(array_digest(a), array_digest(b))

    def test_no_anchor_input_is_not_invented(self):
        p = make_patches(np.zeros((0, 3)), np.empty(0, dtype=int), np.empty(0, dtype=int), np.zeros((0, 2)), np.empty(0, dtype=int), np.zeros((0, 16)))
        self.assertEqual(p['patch_indptr'].tolist(), [0]); self.assertEqual(len(p['xyz']), 0)

    def test_observer_paired_capture_keeps_original_anchors_and_one_copy(self):
        plan = dict(samples=[dict(official_source='train', dataset_index=7, scene_id='s', role='fit')], conditions=['clean', 'pose_mixture'])
        with ZipFile(BytesIO(), 'w', compression=ZIP_STORED) as z:
            obs = Observer(plan, z); f, n, c = voxels(); xy, desc, supported = proposals(); old = {k: v.copy() for k, v in supported.items()}
            for condition in plan['conditions']:
                obs.begin('train', 7, condition); obs.voxels(['A'], f, n, c, [1, 1, 1], [0, 0, 0, 4, 4, 4]); obs.agent(xy, desc, supported)
            obs.finish(plan); self.assertEqual(len(obs.records), 1); self.assertEqual(len(z.namelist()), 1)
            for k in old: np.testing.assert_array_equal(old[k], supported[k])

    def test_observer_rejects_changed_noisy_geometry_and_missing_condition(self):
        plan = dict(samples=[dict(official_source='train', dataset_index=7, scene_id='s', role='fit')], conditions=['clean', 'pose_mixture'])
        with ZipFile(BytesIO(), 'w') as z:
            obs = Observer(plan, z); f, n, c = voxels(); xy, desc, supported = proposals()
            obs.begin('train', 7, 'clean'); obs.voxels(['A'], f, n, c, [1, 1, 1], [0, 0, 0, 4, 4, 4]); obs.agent(xy, desc, supported)
            with self.assertRaisesRegex(AssertionError, 'coverage'): obs.finish(plan)
            obs.begin('train', 7, 'pose_mixture'); f[0, 0, 0] += .01
            obs.voxels(['A'], f, n, c, [1, 1, 1], [0, 0, 0, 4, 4, 4])
            with self.assertRaisesRegex(AssertionError, 'geometry differs'): obs.agent(xy, desc, supported)

    def test_archive_comparison_ignores_zip_timestamps_but_checks_arrays_packets(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a.zip', Path(tmp) / 'b.zip'
            def archive(path, x):
                with ZipFile(path, 'w') as z:
                    data = BytesIO(); np.savez_compressed(data, coordinates=np.array([x], dtype=float)); z.writestr('p.npz', data.getvalue()); z.writestr('packet.bin', b'exact')
            archive(a, 1.); archive(b, 1.); self.assertEqual(compare_archive(a, b), 2)
            archive(b, 2.)
            with self.assertRaisesRegex(AssertionError, 'array bits'): compare_archive(a, b)


if __name__ == '__main__': unittest.main(verbosity=2)
