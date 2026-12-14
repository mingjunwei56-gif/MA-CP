"""Synthetic checks using the original pure pose transform function."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from joint_dataset import JointDataset, AgeDataset, PoseErrorDataset, common_indices, case_plan, tree_hash
from analysis import validate_results, summarize, check_prior_age
from release import read, save
import run as suite
from evaluate import ego_inference
import evaluate as evaluator

HERE = Path(__file__).resolve().parent
SETTINGS = read(HERE/'settings.json')
tree = ast.parse((HERE.parents[2]/'CoSDH-main/opencood/utils/transformation_utils.py').read_text(encoding='utf-8'))
node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'x_to_world')
space = {'np': np}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<original x_to_world>', 'exec'), space)
world = space['x_to_world']
transform_module = ModuleType('opencood.utils.transformation_utils')
transform_module.x_to_world = world


def reseed():
    random.seed(303)
    np.random.seed(303)
    torch.manual_seed(303)


class Base:
    train = False
    proj_first = False
    params = {'noise_setting': {'add_noise': False}, 'comm_range': 50.}
    len_record = [8, 16]
    scenario_database = {0: {}, 1: {}}
    confidence_beta = .9
    confidence_threshold = .3

    def __len__(self):
        return 16

    def return_timestamp_key(self, database, index):
        return f'{index*2:06d}'

    def retrieve_base_data(self, index):
        from collections import OrderedDict
        output = OrderedDict()
        for agent in (1, 2, 3):
            pose = np.array([index*.1 if agent == 1 else 10.*agent+index*.1, agent*.2, 0., 0., 0., 0.])
            output[agent] = dict(ego=agent == 1, frame=index, params={'lidar_pose': pose.copy(), 'lidar_pose_clean': pose.copy()},
                lidar_np=np.array([[index, agent, value, 1.] for value in range(4)]))
        return output

    def get_item_test(self, raw, index):
        from collections import OrderedDict
        output = OrderedDict()
        main = next(iter(raw))
        for agent, content in raw.items():
            ids = [agent]+[other for other in raw if other != agent]
            poses = np.stack([raw[other]['params']['lidar_pose'] for other in ids])
            matrices = {other: world(raw[other]['params']['lidar_pose']) for other in ids}
            pair = np.stack([np.stack([np.linalg.solve(matrices[dest], matrices[source]) for dest in ids]) for source in ids])
            features = np.vstack([raw[other]['lidar_np'][np.random.permutation(4)] for other in ids])
            output['ego' if agent == main else agent] = dict(cav_id_list=ids, lidar_poses=poses.copy(),
                lidar_poses_clean=poses.copy(), pairwise_t_matrix=pair,
                transformation_matrix=np.linalg.solve(world(raw[main]['params']['lidar_pose']), matrices[agent]),
                transformation_matrix_clean=np.linalg.solve(world(raw[main]['params']['lidar_pose']), matrices[agent]),
                processed_lidar={'voxel_features': features}, object_bbx_center=np.array([content['frame']]),
                object_bbx_mask=np.ones(1), object_ids=[content['frame']], label_dict={'gt': content['frame']},
                observation_frame=content['frame'])
        return output

    def __getitem__(self, index):
        return self.get_item_test(self.retrieve_base_data(index), index)


def fake_results():
    plan = case_plan(SETTINGS)
    results = {}
    for case in plan:
        age, xy, yaw = case['age'], int(case['xy'] > 0), int(case['yaw'] > 0)
        ap = .7 if case['mode'] == 'ego' else .9-.1*age-.1*xy-.05*yaw-.05*age*xy
        results[case['name']] = dict(status='ORIGINAL_COSDH_JOINT_CASE_OK', condition=case,
            completed_frames=10, invariant_audit_frames=10, gt_sha256='gt', frame_indices_sha256='frames',
            fixed_inputs_sha256='input'+str(age), clean_links_sha256='links'+str(age), ap30=ap, ap50=ap, ap70=ap)
    return plan, results


class Tests(unittest.TestCase):
    def test_plan_full_factorial_common_frames(self):
        plan = case_plan(SETTINGS)
        self.assertEqual(len(plan), 10)
        factors = {(x['age'], x['xy'], x['yaw']) for x in plan if x['inject']}
        self.assertEqual(len(factors), 8)
        self.assertEqual(common_indices([8, 16], 5), [5, 6, 7, 13, 14, 15])
        self.assertEqual(plan[2]['name'], 'zero')

    def test_joint_keeps_current_ego_and_GT_delays_remote_then_adds_pose_noise(self):
        reseed()
        dataset = JointDataset(Base(), 1, .2, .5, 303)
        with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}):
            item = dataset[13]
        self.assertEqual(item['ego']['observation_frame'], 13)
        self.assertEqual(item[2]['observation_frame'], 12)
        self.assertEqual(item[3]['observation_frame'], 12)
        np.testing.assert_array_equal(item['ego']['object_bbx_center'], [13])
        np.testing.assert_array_equal(item['ego']['lidar_poses'][0], item['ego']['lidar_poses_clean'][0])
        error = dataset.audit[0]['pose']['remote_errors']['2']
        delta = item[2]['lidar_poses'][0]-item[2]['lidar_poses_clean'][0]
        np.testing.assert_allclose(delta[[0, 1, 4]], [error['dx_m'], error['dy_m'], error['dyaw_deg']])
        np.testing.assert_allclose(item['ego']['pairwise_t_matrix'][1, 0], item[2]['transformation_matrix'], atol=1e-12)
        np.testing.assert_allclose(item['ego']['pairwise_t_matrix'][0, 1]@item['ego']['pairwise_t_matrix'][1, 0], np.eye(4), atol=1e-12)
        self.assertEqual(dataset.audit[0]['history']['history_frame'], 12)

    def test_joint_zero_exact_and_pure_age_matches_existing_adapter(self):
        for delay in (0, 1):
            reseed()
            original = AgeDataset(Base(), delay)[13]
            reseed()
            dataset = JointDataset(Base(), delay, 0., 0., 303)
            with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}):
                actual = dataset[13]
            self.assertEqual(tree_hash(original), tree_hash(actual))
        reseed()
        original = Base()[13]
        reseed()
        with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}):
            actual = JointDataset(Base(), 0, 0., 0., 303)[13]
        self.assertEqual(tree_hash(original), tree_hash(actual))

    def test_same_age_same_inputs_links_errors_and_disabled_axes(self):
        signatures = {}
        noises = {}
        with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}):
            for age in (0, 1):
                for xy, yaw in ((0., 0.), (.2, 0.), (0., .5), (.2, .5)):
                    reseed()
                    dataset = JointDataset(Base(), age, xy, yaw, 303)
                    dataset[13]
                    audit = dataset.audit[0]
                    signature = (audit['fixed_inputs_sha256'], audit['clean_links_sha256'])
                    if age in signatures:
                        self.assertEqual(signatures[age], signature)
                    signatures[age] = signature
                    error = audit['pose']['remote_errors']['2']
                    if xy == 0:
                        self.assertEqual((error['dx_m'], error['dy_m']), (0., 0.))
                    if yaw == 0:
                        self.assertEqual(error['dyaw_deg'], 0.)
                    if xy and yaw:
                        noises[age] = error
        self.assertEqual(noises[0], noises[1])

    def test_missing_history_and_scene_boundary(self):
        class Missing(Base):
            def retrieve_base_data(self, index):
                value = super().retrieve_base_data(index)
                if index == 12:
                    del value[3]
                return value
        with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}):
            dataset = JointDataset(Missing(), 1, .2, .5, 303)
            item = dataset[13]
            self.assertNotIn(3, item)
            self.assertEqual(dataset.audit[0]['history']['unavailable_agents'], ['3'])
            with self.assertRaises(AssertionError):
                JointDataset(Base(), 1, .2, .5, 303)[8]

    def test_invariant_rejects_accidental_voxel_mutation(self):
        original = PoseErrorDataset.__getitem__
        def corrupt(instance, index):
            item = original(instance, index)
            item['ego']['processed_lidar']['voxel_features'][0, 0] += 1
            return item
        with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}), \
             patch.object(PoseErrorDataset, '__getitem__', corrupt):
            with self.assertRaisesRegex(AssertionError, 'Pose injection changed'):
                JointDataset(Base(), 1, .2, .5, 303)[13]

    def test_late_range_gate_uses_clean_transform(self):
        with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}):
            dataset = JointDataset(Base(), 1, .2, .5, 303)
            item = dataset[13]
        seen = []
        dataset.history.base.post_processor = SimpleNamespace(
            post_process=lambda selected, output, **kwargs: (seen.extend(selected.keys()) or None, None),
            generate_gt_bbx=lambda data, **kwargs: data['ego']['object_bbx_center'])
        item[2]['transformation_matrix'][0, 3] = 1000.
        dataset.post_process(item, {})
        self.assertIn(2, seen)

    def test_factorial_validation_and_descriptive_contrasts(self):
        plan, results = fake_results()
        self.assertTrue(validate_results(results, plan, 10)['common_frames_and_GT'])
        summary, contrasts = summarize(results, plan)
        self.assertAlmostEqual(contrasts['age_xy_at_yaw0_pp'], -5.)
        self.assertAlmostEqual(contrasts['age_xy_yaw_three_way_pp'], 0.)
        self.assertTrue(summary['age1_xy0.2_yaw0.5']['at_or_below_ego_point_estimate'])
        changed = copy.deepcopy(results)
        changed['age1_xy0.2_yaw0']['clean_links_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Same-age'):
            validate_results(changed, plan, 10)
        changed = copy.deepcopy(results)
        changed['zero']['gt_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Common frames'):
            validate_results(changed, plan, 10)

    def test_prior_reference_missing_match_and_failure(self):
        _, results = fake_results()
        with tempfile.TemporaryDirectory() as directory:
            prior = Path(directory)
            self.assertEqual(check_prior_age(results, prior, read)['status'], 'NOT_AVAILABLE')
            for now, old in {'clean': 'clean', 'ego': 'ego', 'zero': 'zero', 'age1_xy0_yaw0': 'age_1'}.items():
                (prior/old).mkdir()
                save(prior/old/'result.json', results[now])
            self.assertEqual(check_prior_age(results, prior, read)['status'], 'MATCHED')
            wrong = dict(results['ego'], ap70=.1)
            save(prior/'ego/result.json', wrong)
            self.assertEqual(check_prior_age(results, prior, read)['status'], 'FAILED')

    def test_ego_keeps_only_own_voxels_with_same_merged_GT(self):
        gt = torch.ones(2, 8, 3)
        ego = dict(processed_lidar={'voxel_coords': torch.tensor([[0, 1, 2, 3], [1, 1, 2, 3]]),
            'voxel_features': torch.tensor([[1.], [9.]]), 'voxel_num_points': torch.tensor([1, 1])},
            record_len=torch.tensor([2]), pairwise_t_matrix=torch.eye(4).expand(1, 2, 2, 4, 4))
        def model(value):
            self.assertEqual(value['record_len'].item(), 1)
            self.assertEqual(value['processed_lidar']['voxel_features'].tolist(), [[1.]])
            self.assertEqual(tuple(value['pairwise_t_matrix'].shape), (1, 1, 1, 4, 4))
            return {}
        dataset = SimpleNamespace(post_process=lambda data, output: (None, None, gt),
            post_processor=SimpleNamespace(generate_gt_bbx=lambda *a, **kw: gt.clone()))
        result = ego_inference({'ego': ego}, model, dataset)
        self.assertTrue(torch.equal(result['gt_box_tensor'], gt))
        self.assertEqual(ego['record_len'].item(), 2)

    def test_suite_driver_all_cases_zero_archive_and_summary(self):
        from joint_dataset import load_reference
        archive = load_reference('_test_joint_archive', 'age_sensitivity_v1', 'prediction_archive.py')
        plan, results = fake_results()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'run'
            def run_case(command, **kwargs):
                self.assertEqual(kwargs['env']['PYTHONHASHSEED'], '0')
                name = command[command.index('--case')+1]
                destination = Path(command[command.index('--output-dir')+1])
                destination.mkdir()
                save(destination/'result.json', results[name])
                value = np.array([0. if name in ('zero', 'clean') else 1.])
                archive.write_predictions(destination/'predictions.zip', [dict(pred_boxes=value, pred_scores=value, gt_boxes=value) for _ in range(10)])
                return SimpleNamespace(returncode=0)
            with patch.object(suite, 'verify', return_value={}), patch.object(suite, 'check_baseline', return_value={}), \
                 patch.object(suite.subprocess, 'run', side_effect=run_case), \
                 patch.object(sys, 'argv', ['run.py', '--stage', 'smoke', '--output-dir', str(out)]):
                suite.main()
            summary = read(out/'suite_result.json')
            self.assertEqual(summary['status'], 'JOINT_SPATIOTEMPORAL_SMOKE_OK')
            self.assertEqual(summary['completed_cases'], 10)
            self.assertEqual(summary['zero_predictions_verified_frames'], 10)
            self.assertTrue((out/'conclusions.txt').is_file())

    def test_case_evaluator_complete_with_synthetic_model_data_and_AP_stubs(self):
        # Exercise loading/seeding/data composition/traversal/audits/ZIP and
        # result emission. Stub AP values are NOT real detection measurements.
        from torch import nn
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor([1.]))
            def cuda(self):
                return self
        class TestData(Base):
            def collate_batch_test(self, batch):
                return batch[0]
        model = Model()
        config = dict(root_dir='data/train', test_dir='data/test', fusion={'core_method': 'original'}, noise_setting={'add_noise': False})
        yaml_module = ModuleType('opencood.hypes_yaml.yaml_utils')
        yaml_module.load_yaml = lambda *a, **kw: copy.deepcopy(config)
        tools_module = ModuleType('opencood.tools')
        tools_module.train_utils = SimpleNamespace(create_model=lambda cfg: model, to_device=lambda batch, device: batch)
        def infer(batch, network, dataset):
            gt = torch.tensor([[float(batch['ego']['observation_frame'])]])
            return dict(gt_box_tensor=gt, pred_box_tensor=torch.zeros(1, 8, 3), pred_score=torch.ones(1))
        tools_module.inference_utils = SimpleNamespace(inference_late_fusion=infer)
        data_module = ModuleType('opencood.data_utils.datasets')
        data_module.build_dataset = lambda *a, **kw: TestData()
        utils_module = ModuleType('opencood.utils')
        utils_module.eval_utils = SimpleNamespace(
            caluclate_tp_fp=lambda pred, score, gt, stats, iou: (stats[iou]['tp'].append(1), stats[iou]['fp'].append(0)),
            eval_final_results=lambda *a, **kw: (.9, .8, .7))
        modules = {'opencood.hypes_yaml.yaml_utils': yaml_module, 'opencood.tools': tools_module,
            'opencood.data_utils.datasets': data_module, 'opencood.utils': utils_module,
            'opencood.utils.transformation_utils': transform_module}
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)/'model'
            model_dir.mkdir()
            torch.save(model.state_dict(), model_dir/'net_epoch26.pth')
            out = Path(directory)/'case'
            with patch.dict(sys.modules, modules), patch.dict('os.environ', {'PYTHONHASHSEED': '0'}), \
                 patch.object(evaluator, 'verify', return_value={}), patch.object(evaluator, 'check_baseline', return_value={}), \
                 patch.object(evaluator, 'source_hashes', return_value={}), patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(sys, 'argv', ['evaluate.py', '--upstream-root', directory, '--model-dir', str(model_dir),
                    '--case', 'age1_xy0.2_yaw0.5', '--frames', '2', '--output-dir', str(out)]):
                evaluator.main()
            result = read(out/'result.json')
            self.assertEqual(result['status'], 'ORIGINAL_COSDH_JOINT_CASE_OK')
            self.assertEqual(result['completed_frames'], 2)
            self.assertEqual(result['invariant_audit_frames'], 2)
            rows = [json.loads(line) for line in (out/'frames.jsonl').read_text().splitlines()]
            self.assertEqual([row['history']['history_frame'] for row in rows], [4, 5])
            self.assertEqual(read(out/'frame_indices.json'), [5, 6])


if __name__ == '__main__':
    unittest.main()
