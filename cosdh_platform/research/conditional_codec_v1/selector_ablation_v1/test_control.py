import copy
import unittest
from unittest.mock import patch

import torch
from control_codec import SenderOnlyPolicyCodec
from increment_codec import SemanticIncrementCodec
from test_increment import fixture, Tests as OriginalTests
from run_control import compare

torch.set_num_threads(1)


class ControlTests(unittest.TestCase):
    def pair(self):
        _, template, fa, fb = fixture()
        torch.manual_seed(303)
        normal = SemanticIncrementCodec(template.cfg, template.settings)
        after_normal = torch.get_rng_state().clone()
        torch.manual_seed(303)
        control = SenderOnlyPolicyCodec(template.cfg, template.settings)
        self.assertTrue(torch.equal(after_normal, torch.get_rng_state()))
        self.assertEqual(list(normal.state_dict()), list(control.state_dict()))
        for key, value in normal.state_dict().items():
            self.assertTrue(torch.equal(value, control.state_dict()[key]), key)
        return normal, control, fa, fb

    def test_same_initialization_and_policy_ignores_only_summary(self):
        normal, control, fa, _ = self.pair()
        q = torch.ones(1, normal.cfg['summary_channels'], 4, 6)
        self.assertTrue(torch.equal(control.policies[0](fa[0], q), control.policies[0](fa[0], -q)))
        self.assertFalse(torch.equal(normal.policies[0](fa[0], q), normal.policies[0](fa[0], -q)))
        self.assertFalse(torch.equal(control.policies[0](fa[0], q), control.policies[0](-fa[0], q)))

    def test_true_summary_reaches_encoder_and_dense_output_cost_unchanged(self):
        normal, control, fa, fb = self.pair()
        captured = []
        handle = control.encoders[0].register_forward_pre_hook(lambda module, inputs: captured.append(inputs[1].clone()))
        normal.eval(); control.eval()
        normal.selection_mode = control.selection_mode = 'dense'
        with torch.no_grad():
            a = normal(fa, fb, torch.eye(4))
            b = control(fa, fb, torch.eye(4))
        handle.remove()
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        self.assertEqual(normal.last_ledger, control.last_ledger)
        self.assertGreater(control.last_ledger['by_kind']['summary'], 0)
        self.assertGreater(int(torch.count_nonzero(captured[0])), 0)

    def test_original_task_rate_gradient_and_frozen_weight_guard(self):
        with patch('test_increment.SemanticIncrementCodec', SenderOnlyPolicyCodec):
            OriginalTests('test_task_and_rate_gradients_reach_selector_only').test_task_and_rate_gradients_reach_selector_only()

    def test_comparison_rejects_changed_inputs_and_preserves_unfavorable_results(self):
        row = dict(frames=1980, gt_sha256='same', ap30=.9, ap50=.85, ap70=.8,
                   mean_application_bytes=100., mean_feedback_bytes=10., selected_fraction=.3)
        reference = dict(sample_indices=[1, 2], processed_lidar_sha256='same',
                         results={mode: dict(row) for mode in ('ego', 'dense_conditional', 'semantic_increment')})
        candidate = copy.deepcopy(reference)
        candidate['results']['semantic_increment']['ap70'] = .7
        candidate['results']['semantic_increment']['mean_application_bytes'] = 120.
        result = compare(reference, candidate)
        self.assertAlmostEqual(result['ap70_change_pp'], -10.)
        self.assertEqual(result['application_bytes_change'], 20.)
        candidate['processed_lidar_sha256'] = 'different'
        with self.assertRaises(ValueError):
            compare(reference, candidate)
        candidate = copy.deepcopy(reference)
        candidate['results']['dense_conditional']['ap70'] += .01
        with self.assertRaises(ValueError):
            compare(reference, candidate)


if __name__ == '__main__':
    unittest.main()
