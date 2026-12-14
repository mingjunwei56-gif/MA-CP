"""Regression checks for validation RNG and retained failure evidence."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from evaluation_repro import capture_rng, restore_rng, prepare_reference_validation, persist_reference_check
from recover_evaluation import saved_ap, recover_metrics

HERE = Path(__file__).resolve().parent


class FakeCodec(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        self.layer = nn.Linear(2, 2)


def seeded(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def fake_build(args, config, train=False, split='validate'):
    assert not train and split == 'validate'
    # Exercise Python/NumPy/Torch constructor side effects as well as point shuffling.
    random.random()
    np.random.random(7)
    base = nn.Linear(2, 2)
    return {}, base, object(), None


class Tests(unittest.TestCase):
    def test_training_consumption_changes_points_but_fresh_reference_restores_them(self):
        source = HERE.parents[3]/'CoSDH-main/opencood/utils/pcd_utils.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'shuffle_points')
        scope = dict(np=np)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
        shuffle = scope['shuffle_points']
        config = dict(seed=303, device='cpu')
        seeded(303)
        _, base, _, _ = fake_build(None, config)
        codec = FakeCodec(config, 'conditional')
        state = dict(codec=deepcopy(codec.state_dict()))
        points = np.arange(400).reshape(100, 4)
        reference = shuffle(points)
        for _ in range(23):
            shuffle(points)
        self.assertFalse(np.array_equal(reference, shuffle(points)))
        phase1 = SimpleNamespace(seed=seeded, build=fake_build)
        _, _, saved_state = prepare_reference_validation(phase1, None, config, state, FakeCodec, base)
        np.random.random(31)  # Logging/setup after preparing must not matter.
        restore_rng(saved_state)
        np.testing.assert_array_equal(reference, shuffle(points))

    def test_rng_roundtrip_includes_python_numpy_and_torch(self):
        seeded(303)
        snapshot = capture_rng()
        a = (random.random(), np.random.random(), torch.rand(3))
        restore_rng(snapshot)
        b = (random.random(), np.random.random(), torch.rand(3))
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[2], b[2]))

    def test_failure_persists_exact_differences_without_relaxing_threshold(self):
        reference = dict(frames=1980, gt_sha256='same', ap30=.94, ap50=.91, ap70=.8104810293948678)
        current = dict(reference, ap70=.81049)
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            checks = persist_reference_check(out, dict(dense_conditional=current), reference)
            self.assertEqual(checks['status'], 'FAILED')
            self.assertEqual(checks['tolerance'], 1e-7)
            self.assertTrue((out/'comparison.json').is_file())
            self.assertEqual(json.loads((out/'reference_check.json').read_text())['current'], current)
            self.assertAlmostEqual(checks['ap_difference']['ap70'], current['ap70']-reference['ap70'])

    def test_reference_match_partial_and_gt_mismatch_status(self):
        ref = dict(frames=1980, gt_sha256='same', ap30=.94, ap50=.91, ap70=.81)
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            self.assertEqual(persist_reference_check(out, dict(dense_conditional=ref), ref)['status'], 'MATCHED')
            changed = dict(ref, gt_sha256='different')
            self.assertEqual(persist_reference_check(out, dict(dense_conditional=changed), ref)['status'], 'FAILED')
            self.assertEqual(persist_reference_check(out, dict(dense_conditional=changed), ref, True)['status'], 'SKIPPED_PARTIAL')

    def test_recover_saved_yaml_and_accounting_without_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            row = dict(dataset_index=0, variants={})
            for mode in ('ego', 'dense_conditional', 'semantic_increment'):
                folder = directory/mode
                folder.mkdir()
                (folder/f'eval_{mode}.yaml').write_text('ap30: 0.94\nap_50: 0.91\nap_70: 0.8104810293948678\nmpre_70:\n- 1.0\n')
                row['variants'][mode] = dict(detection_loss=.3, incremental_task_utility=.1,
                    ledger=dict(total_application_bytes=123, by_kind={'summary': 20, 'feature': 103},
                                scales=[dict(selected=2, total=10)]))
            (directory/'frame_results.jsonl').write_text(json.dumps(row)+'\n')
            result = recover_metrics(directory)
            self.assertEqual(result['dense_conditional']['ap70'], .8104810293948678)
            self.assertEqual(result['semantic_increment']['mean_application_bytes'], 123)
            self.assertEqual(result['semantic_increment']['selected_fraction'], .2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
