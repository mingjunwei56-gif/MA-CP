"""Use actual original Where2comm/Communication/MaxFusion definitions on CPU."""
import ast
import copy
from io import BytesIO
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diagnostic_dataset import DiagnosticDataset
from geometry_intervention import GeometryIntervention, MODES, variant_batch, compare_masks
from diagnostic_logic import check_references, summarize
from run_diagnostic import prediction_arrays, compare_arrays, write_prediction, load_prediction
import run_diagnostic as driver
from diagnostic_release import read, save
from test_joint import Base, reseed, transform_module
from joint_dataset import tree_hash, common_indices, AgeDataset

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parents[2]/'CoSDH-main'


def execute_definitions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise AssertionError('Expected original definitions missing')
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)


SPACE = dict(torch=torch, nn=nn, F=F, np=np, random=random)
execute_definitions(UPSTREAM/'opencood/models/sub_modules/torch_transformation_utils.py', ['warp_affine_simple'], SPACE)
execute_definitions(UPSTREAM/'opencood/utils/transformation_utils.py', ['normalize_pairwise_tfm'], SPACE)
execute_definitions(UPSTREAM/'opencood/models/comm_modules/where2comm.py', ['Communication'], SPACE)
execute_definitions(UPSTREAM/'opencood/models/fuse_modules/fusion_in_one.py', ['regroup', 'MaxFusion', 'Where2comm'], SPACE)


class Scatter(nn.Module):
    ny = 8
    nx = 10
    def forward(self, value):
        return dict(spatial_features=value)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.scatter = Scatter()
        self.voxel_size = [1., 1., 4.]
        self.fusion_net = nn.ModuleList(SPACE['Where2comm'](dict(fully=False, fusion='max', communication={'threshold': .55}), 4) for _ in range(3))

    def cuda(self):
        return self

    def forward(self, data):
        self.scatter(data['features'][0])
        affine = SPACE['normalize_pairwise_tfm'](data['pairwise_t_matrix'].clone(), 8, 10, 1.)
        return [module(feature, data['psm'], data['record_len'], affine, data['req'])[0]
                for module, feature in zip(self.fusion_net, data['features'])]


def fixture(n=2):
    model = Model().eval()
    clean_pair = np.tile(np.eye(4), (n, n, 1, 1))
    noisy_pair = clean_pair.copy()
    if n > 1:
        noisy_pair[0, 1, 0, 3] = -1.4
        noisy_pair[1, 0, 0, 3] = 1.4
        clean_pair[0, 1, 0, 3] = -.2
        clean_pair[1, 0, 0, 3] = .2
    features = [torch.arange(n*4*h*w).reshape(n, 4, h, w).float()/100 for h, w in ((8, 10), (4, 5), (2, 3))]
    psm = torch.full((n, 2, 8, 10), -10.)
    psm[:, :, :, ::2] = 10.
    req = torch.ones(n, 1, 8, 10)
    req[:, :, 2:4, 3:6] = 0.
    content = dict(features=features, psm=psm, req=req, record_len=torch.tensor([n]),
        pairwise_t_matrix=torch.from_numpy(noisy_pair[None]), transformation_matrix=torch.eye(4), cav_id_list=list(range(n)))
    batch = {'ego': content}
    snapshot = {'ego': dict(pairwise_t_matrix=clean_pair.copy(), transformation_matrix=np.eye(4), cav_id_list=list(range(n)))}
    return model, batch, snapshot


def same_features(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


class Tests(unittest.TestCase):
    def test_real_original_forward_identity_clean_oracle_and_component_invariants(self):
        model, batch, snapshot = fixture()
        with torch.no_grad():
            direct = model(batch['ego'])
            direct_clean = model(variant_batch(batch, snapshot, clean_pair=True, clean_late=True)['ego'])
        adapter = GeometryIntervention(model, SPACE['normalize_pairwise_tfm'])
        masks, features, outputs = {}, {}, {}
        before = tree_hash(batch)
        for mode in MODES:
            with torch.no_grad(), adapter.mode(mode, batch, snapshot) as variant:
                outputs[mode] = model(variant['ego'])
            masks[mode] = dict(adapter.masks)
            features[mode] = dict(adapter.feature_inputs)
            self.assertEqual(len(adapter.warp_audit), 9 if MODES[mode][2] else 0)
            self.assertEqual(tree_hash(batch), before)
            self.assertTrue(all('forward' not in module.__dict__ for module in model.fusion_net))
        self.assertTrue(same_features(direct, outputs['native_reference']))
        self.assertTrue(same_features(direct, outputs['identity']))
        self.assertTrue(same_features(direct_clean, outputs['both_oracle']))
        self.assertTrue(same_features(direct_clean, outputs['clean_pose_reference']))
        self.assertFalse(same_features(outputs['identity'], outputs['selection_oracle']))
        self.assertFalse(same_features(outputs['identity'], outputs['alignment_oracle']))
        for scale in masks['identity']:
            self.assertTrue(torch.equal(masks['identity'][scale], masks['alignment_oracle'][scale]))
            self.assertTrue(torch.equal(masks['selection_oracle'][scale], masks['both_oracle'][scale]))
            self.assertTrue(torch.equal(masks['both_oracle'][scale], masks['clean_pose_reference'][scale]))
            for mode in MODES:
                self.assertTrue(torch.equal(features['identity'][scale], features[mode][scale]))
        difference = compare_masks(masks['identity'], masks['selection_oracle'])
        self.assertGreater(sum(row['flipped'] for row in difference.values()), 0)

    def test_route_roles_use_the_declared_geometries(self):
        model, batch, snapshot = fixture()
        adapter = GeometryIntervention(model, SPACE['normalize_pairwise_tfm'])
        for mode, expected in (('identity', [False, False, False]), ('selection_oracle', [True, True, False]),
                               ('alignment_oracle', [False, False, True]), ('both_oracle', [True, True, True])):
            with torch.no_grad(), adapter.mode(mode, batch, snapshot) as variant:
                model(variant['ego'])
            for scale in range(3):
                rows = [row for row in adapter.warp_audit if row['scale'] == scale]
                self.assertEqual([row['role'] for row in rows], ['validity', 'confidence', 'feature'])
                self.assertEqual([row['clean_historical_pose'] for row in rows], expected)

    def test_exception_restores_original_global_function_methods_and_hooks(self):
        model, batch, snapshot = fixture()
        warp = SPACE['warp_affine_simple']
        adapter = GeometryIntervention(model, SPACE['normalize_pairwise_tfm'])
        calls = []
        def fail(src, matrix, size, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('intentional synthetic warp failure')
            return warp(src, matrix, size, *args, **kwargs)
        SPACE['warp_affine_simple'] = fail
        try:
            with self.assertRaisesRegex(RuntimeError, 'intentional synthetic'):
                with adapter.mode('both_oracle', batch, snapshot) as variant:
                    model(variant['ego'])
            self.assertIs(SPACE['warp_affine_simple'], fail)
            self.assertFalse(adapter.active)
            self.assertTrue(all('forward' not in module.__dict__ for module in model.fusion_net))
            self.assertTrue(all(not module.naive_communication._forward_hooks and not module._forward_pre_hooks for module in model.fusion_net))
        finally:
            SPACE['warp_affine_simple'] = warp
        with adapter.mode('identity', batch, snapshot) as variant:
            model(variant['ego'])

    def test_snapshot_is_exact_pre_noise_historical_geometry(self):
        settings = dict(age_frames=1, xy_std_m_per_axis=.2, yaw_std_deg=.5, seed=303)
        reseed()
        dataset = DiagnosticDataset(Base(), settings)
        with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}):
            item = dataset[13]
        snapshot = dataset.clean_snapshot
        reseed()
        original_history = AgeDataset(Base(), 1)[13]
        self.assertEqual(item[2]['observation_frame'], 12)
        for key in snapshot:
            self.assertEqual(set(snapshot[key]), {'pairwise_t_matrix', 'transformation_matrix', 'cav_id_list'})
            np.testing.assert_array_equal(snapshot[key]['transformation_matrix'], item[key]['transformation_matrix_clean'])
            np.testing.assert_array_equal(snapshot[key]['transformation_matrix'], original_history[key]['transformation_matrix'])
            np.testing.assert_array_equal(snapshot[key]['pairwise_t_matrix'], original_history[key]['pairwise_t_matrix'])
        self.assertFalse(np.array_equal(snapshot['ego']['pairwise_t_matrix'], item['ego']['pairwise_t_matrix']))
        self.assertEqual(dataset.audit[-1]['frame'], 13)

    def test_late_transform_replacement_is_separate_and_original_input_unchanged(self):
        _, batch, snapshot = fixture()
        batch['ego']['transformation_matrix'][0, 3] = 9.
        before = tree_hash(batch)
        selected = variant_batch(batch, snapshot)
        aligned = variant_batch(batch, snapshot, clean_late=True)
        self.assertIs(selected['ego']['pairwise_t_matrix'], batch['ego']['pairwise_t_matrix'])
        self.assertIs(aligned['ego']['pairwise_t_matrix'], batch['ego']['pairwise_t_matrix'])
        self.assertEqual(float(selected['ego']['transformation_matrix'][0, 3]), 9.)
        self.assertEqual(float(aligned['ego']['transformation_matrix'][0, 3]), 0.)
        self.assertEqual(tree_hash(batch), before)

    def test_single_agent_empty_remote_masks(self):
        model, batch, snapshot = fixture(n=1)
        adapter = GeometryIntervention(model, SPACE['normalize_pairwise_tfm'])
        for mode in MODES:
            with adapter.mode(mode, batch, snapshot) as variant:
                model(variant['ego'])
            counts = compare_masks(adapter.masks, adapter.masks)
            self.assertEqual(sum(row['remote_cells'] for row in counts.values()), 0)

    def test_prediction_archives_and_reference_check_reject_changes(self):
        values = dict(pred_boxes=np.ones((1, 8, 3), np.float32), pred_scores=np.ones(1, np.float32), gt_boxes=np.ones((1, 8, 3), np.float32))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'predictions.zip'
            with ZipFile(path, 'w') as archive:
                write_prediction(archive, 0, values)
            with ZipFile(path) as archive:
                restored = load_prediction(archive, 0)
            compare_arrays(values, restored, 'synthetic roundtrip')
            wrong = dict(restored, pred_scores=np.zeros(1, np.float32))
            with self.assertRaisesRegex(AssertionError, 'Bitwise'):
                compare_arrays(values, wrong, 'tamper')
        rows = {name: dict(frames=2, gt_sha256='gt', frame_indices_sha256='frames', ap30=.9, ap50=.8, ap70=.7) for name in MODES}
        reference = dict(completed_frames=2, gt_sha256='gt', frame_indices_sha256='frames', fixed_inputs_sha256='input', clean_links_sha256='links', ap30=.9, ap50=.8, ap70=.7)
        prior = {'age1_xy0.2_yaw0.5': reference, 'age1_xy0_yaw0': reference}
        self.assertEqual(check_references(rows, prior, [5, 6], 'input', 'links', False), [])
        rows['both_oracle']['ap70'] = .71
        self.assertIn('both_oracle:ap70', check_references(rows, prior, [5, 6], 'input', 'links', False))
        report = summarize(rows, .75, .9)
        self.assertAlmostEqual(report['both_clean_change_pp'], 1.)
        self.assertAlmostEqual(report['selection_alignment_interaction_pp'], 1.)
        rows['alignment_oracle']['ap70'] = .6
        self.assertLess(summarize(rows, .75, .9)['alignment_clean_change_pp'], 0.)

    def test_complete_driver_with_real_original_fusion_and_synthetic_AP_stubs(self):
        import release as parent_release
        from evaluate import seed_data
        from torch.utils.data import DataLoader, Subset
        class Data(Base):
            def collate_batch_test(self, values):
                item = values[0]
                output = {}
                for key, content in item.items():
                    n = len(content['cav_id_list'])
                    features = [torch.arange(n*4*h*w).reshape(n, 4, h, w).float()/100 for h, w in ((8, 10), (4, 5), (2, 3))]
                    psm = torch.full((n, 2, 8, 10), -10.)
                    psm[:, :, :, ::2] = 10.
                    output[key] = dict(content, features=features, psm=psm, req=torch.ones(n, 1, 8, 10),
                        record_len=torch.tensor([n]), pairwise_t_matrix=torch.from_numpy(content['pairwise_t_matrix'][None].copy()),
                        transformation_matrix=torch.from_numpy(content['transformation_matrix'].copy()).float())
                return output
        def infer(batch, model, dataset):
            fused = model(batch['ego'])
            scalar = fused[0].mean()
            return dict(pred_box_tensor=torch.ones(1, 8, 3)*scalar, pred_score=scalar.sigmoid().reshape(1),
                gt_box_tensor=torch.tensor(batch['ego']['object_bbx_center']).reshape(1, 1))
        settings = dict(read(HERE/'settings.json'), expected_full_frames=6, smoke_frames=2)
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)/'project'
            here = project/'cosdh_platform/experiments/selection_alignment_diagnostic_v1'
            parent = here.parent/'joint_spatiotemporal_v1'
            source = parent/'runs/source'
            joint_case, age_case = source/'age1_xy0.2_yaw0.5', source/'age1_xy0_yaw0'
            here.mkdir(parents=True)
            joint_case.mkdir(parents=True)
            age_case.mkdir()
            save(here/'settings.json', settings)
            save(parent/'manifest.json', {})
            save(source/'plan.json', dict(release_sha256={}, baseline={}))
            save(source/'suite_result.json', dict(status='JOINT_SPATIOTEMPORAL_FULL_OK', prior_age_reference={'status': 'MATCHED'}))
            indices = common_indices(Data.len_record, 5)
            save(joint_case/'frame_indices.json', indices)
            model = Model().eval()
            weight = project/'CoSDH-main/opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18/net_epoch26.pth'
            weight.parent.mkdir(parents=True)
            torch.save(model.state_dict(), weight)
            data = DiagnosticDataset(Data(), settings)
            seed_data(303)
            with patch.dict(sys.modules, {'opencood.utils.transformation_utils': transform_module}), \
                 ZipFile(joint_case/'predictions.zip', 'w') as joint_zip, ZipFile(age_case/'predictions.zip', 'w') as age_zip:
                for position, batch in enumerate(DataLoader(Subset(data, indices), batch_size=1, num_workers=0, collate_fn=data.collate_batch_test)):
                    write_prediction(joint_zip, position, prediction_arrays(infer(batch, model, data)))
                    clean = variant_batch(batch, data.clean_snapshot, clean_pair=True, clean_late=True)
                    write_prediction(age_zip, position, prediction_arrays(infer(clean, model, data)))
            (joint_case/'frames.jsonl').write_text('\n'.join(__import__('json').dumps(row) for row in data.audit)+'\n', encoding='utf-8')
            save(source/'partial_results.json', {'age1_xy0.2_yaw0.5': {'condition': dict(name='age1_xy0.2_yaw0.5', mode='collaborative', inject=True, age=1, xy=.2, yaw=.5)},
                'ego': {'ap70': .75}, 'clean': {'ap70': .9}})
            yaml = types.ModuleType('opencood.hypes_yaml.yaml_utils')
            yaml.load_yaml = lambda *a, **kw: dict(root_dir='train', test_dir='test', fusion={}, noise_setting={'add_noise': False})
            tools = types.ModuleType('opencood.tools')
            tools.train_utils = types.SimpleNamespace(create_model=lambda cfg: Model(), to_device=lambda batch, device: batch)
            tools.inference_utils = types.SimpleNamespace(inference_late_fusion=infer)
            datasets = types.ModuleType('opencood.data_utils.datasets')
            datasets.build_dataset = lambda *a, **kw: Data()
            utils = types.ModuleType('opencood.utils')
            utils.eval_utils = types.SimpleNamespace(caluclate_tp_fp=lambda *a, **kw: None, eval_final_results=lambda *a, **kw: (.9, .8, .7))
            transforms = types.ModuleType('opencood.utils.transformation_utils')
            transforms.x_to_world = transform_module.x_to_world
            transforms.normalize_pairwise_tfm = SPACE['normalize_pairwise_tfm']
            modules = {'opencood.hypes_yaml.yaml_utils': yaml, 'opencood.tools': tools,
                'opencood.data_utils.datasets': datasets, 'opencood.utils': utils, 'opencood.utils.transformation_utils': transforms}
            out = here/'runs/smoke_fixture'
            with patch.dict(sys.modules, modules), patch.dict('os.environ', {'PYTHONHASHSEED': '0'}), \
                 patch.object(driver, 'HERE', here), patch.object(driver, 'PARENT', parent), patch.object(driver, 'verify', return_value={}), \
                 patch.object(parent_release, 'check_baseline', return_value={}), patch.object(parent_release, 'source_hashes', return_value={}), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(sys, 'argv', ['run_diagnostic.py', '--task', 'smoke', '--source-run', str(source), '--output-dir', str(out)]):
                driver.main()
            report = read(out/'result.json')
            self.assertEqual(report['status'], 'SELECTION_ALIGNMENT_SMOKE_OK')
            self.assertEqual(report['identity_bitwise_verified_frames'], 2)
            self.assertEqual(report['oracle_routing_bitwise_verified_frames'], 2)
            self.assertEqual(report['previous_joint_prediction_bitwise_verified_frames'], 2)
            self.assertEqual(report['previous_age_prediction_bitwise_verified_frames'], 2)
            self.assertEqual(len(report['results']), 6)


if __name__ == '__main__':
    unittest.main()
