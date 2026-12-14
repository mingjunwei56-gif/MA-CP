"""Exercise the evaluation driver end-to-end with synthetic model/data/AP stubs."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

import run_error
from release import save, sha
from test_spatial import fixture
from evaluation_repro import tensor_mapping_hash


class DriverTest(unittest.TestCase):
    def test_complete_driver_reference_accounting_and_identity(self):
        import run_joint
        import run_increment as engine
        import evaluation_repro

        clean, _, fa, fb = fixture()
        config = dict(clean.cfg, seed=303, workers=0, device='cpu', checkpoint_epoch=26)
        settings = dict(clean.settings, seed=303)
        with torch.no_grad():
            clean(fa, fb, torch.eye(4))
        ledger = clean.last_ledger
        selected = sum(x['selected'] for x in ledger['scales'])
        positions = sum(x['total'] for x in ledger['scales'])
        gt = torch.tensor([[1., 2., 3.]])
        processed = {'voxel_features': torch.tensor([[1., 2.]])}
        data = [{'ego': {'processed_lidar': processed}}, None, {'ego': {'processed_lidar': processed}}]
        post = SimpleNamespace(generate_gt_bbx=lambda *a, **kw: gt.clone(),
            post_process=lambda *a, **kw: (torch.zeros(1, 8, 3), torch.ones(1)))
        dataset = SimpleNamespace(post_processor=post, confidence_beta=.9, confidence_threshold=.3)

        class Wrapper(nn.Module):
            def __init__(self, base, codec):
                super().__init__()
                self.perception, self.codec = base, codec

            def extract(self, ego):
                return fa, fb, torch.eye(4)

            def detect(self, fused):
                return {'cls_preds': fused[0].mean(1), 'reg_preds': fused[1].mean(1)}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'project/cosdh_platform/research/conditional_codec_v1'
            here, joint, run = root/'summary_spatial_error_v1', root/'joint_sender_v1', root/'joint_sender_v1/runs/source'
            here.mkdir(parents=True)
            (run/'separate').mkdir(parents=True)
            save(here/'settings.json', json.loads((run_error.HERE/'settings.json').read_text(encoding='utf-8')))
            save(joint/'settings.json', settings)
            warm = root/'runs/train_one_epoch_20261201_000105/conditional/best.pth'
            warm.parent.mkdir(parents=True)
            torch.save({'config': config}, warm)
            checkpoint = run/'separate/joint.pth'
            torch.save(dict(architecture='separate', settings=settings, codec_config=config,
                            warm_start_sha256=sha(warm), codec=clean.state_dict()), checkpoint)
            backbone = here.parents[3]/'CoSDH-main/opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18/net_epoch26.pth'
            backbone.parent.mkdir(parents=True)
            backbone.write_bytes(b'synthetic checkpoint fixture, not real AP')
            save(run/'provenance.json', dict(release_sha256={}, settings=settings, codec_config=config,
                immutable_inputs_sha256={str(warm): sha(warm)}, backbone_sha256=sha(backbone), original_source_sha256={'fixture': 'source'}))
            save(run/'evaluation_checkpoints.json', {str(checkpoint): sha(checkpoint)})
            save(run/'training_comparison.json', {'status': 'MATCHED_INITIALIZATION_AND_TRAINING_INPUTS'})
            inputs = hashlib.sha256()
            for index in (0, 2):
                inputs.update(f'{index}:{tensor_mapping_hash(processed)}'.encode())
            row = dict(frames=2, gt_sha256=hashlib.sha256(gt.numpy().tobytes()*2).hexdigest(), ap30=.9, ap50=.8, ap70=.7,
                mean_application_bytes=ledger['total_application_bytes'], mean_feedback_bytes=ledger['by_kind']['summary'],
                selected_fraction=selected/positions)
            save(run/'result.json', dict(status='JOINT_SENDER_VALIDATION_COMPLETED', sample_indices=[0, 2],
                processed_lidar_sha256=inputs.hexdigest(), results={'separate_0.50': row}))
            base = nn.Linear(1, 1)
            fake_phase = SimpleNamespace(seed=lambda value: None, source_hashes=lambda path: {'fixture': 'source'},
                build=lambda *a, **kw: ({'preprocess': {'cav_lidar_range': [-12., -8., -3., 12., 8., 1.]}}, base, dataset, None),
                loader=lambda *a, **kw: data)
            fake_utils = ModuleType('opencood.tools.train_utils')
            fake_utils.to_device = lambda batch, device: batch
            fake_eval = SimpleNamespace(caluclate_tp_fp=lambda *a, **kw: None, eval_final_results=lambda *a, **kw: (.9, .8, .7))
            fake_opencood_utils = ModuleType('opencood.utils')
            fake_opencood_utils.eval_utils = fake_eval
            output = here/'runs/evaluate_fixture'
            with patch.object(run_error, 'HERE', here), patch.object(run_error, 'ROOT', root), patch.object(run_error, 'JOINT', joint), \
                 patch.object(run_error, 'verify', return_value={}), patch.object(run_joint, 'verify', return_value={}), \
                 patch.object(engine, 'verify', return_value={}), patch.object(engine, 'phase1', fake_phase), \
                 patch.object(engine, 'FrozenCoSDHPair', Wrapper), patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(evaluation_repro, 'prepare_reference_validation', return_value=(dataset, None, {})), \
                 patch.object(evaluation_repro, 'restore_rng'), patch.object(evaluation_repro, 'rng_fingerprint', return_value='fixture'), \
                 patch.dict(sys.modules, {'opencood.tools.train_utils': fake_utils, 'opencood.utils': fake_opencood_utils}), \
                 patch.object(sys, 'argv', ['run_error.py', '--task', 'evaluate', '--run-dir', str(run), '--output-dir', str(output)]):
                run_error.main()
            result = json.loads((output/'result.json').read_text(encoding='utf-8'))
            self.assertEqual(result['status'], 'SUMMARY_SPATIAL_EVALUATE_COMPLETED')
            self.assertEqual(result['zero_reference'], 'MATCHED')
            self.assertEqual(result['identity_verified_frames'], 2)
            self.assertEqual(result['identity_max_abs_difference'], 0.)
            self.assertEqual(len(result['results']), 7)
            self.assertEqual(result['results']['zero']['mask_flip_fraction'], 0.)
            records = [json.loads(line) for line in (output/'frames.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]['cases']['zero']['error'], dict(dx_m=0., dy_m=0., yaw_deg=0.))


if __name__ == '__main__':
    unittest.main()
