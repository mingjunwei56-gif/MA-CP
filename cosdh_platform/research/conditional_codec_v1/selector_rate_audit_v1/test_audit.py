import copy
from pathlib import Path
import sys
import unittest

import torch
from audit_logic import THRESHOLDS, reference_errors, rate_comparison

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'selector_ablation_v1'))
from control_codec import SenderOnlyPolicyCodec
from test_increment import fixture

torch.set_num_threads(1)


class Tests(unittest.TestCase):
    def test_nearest_bytes_is_not_best_ap_and_no_interpolation(self):
        target = dict(mean_application_bytes=100., ap70=.8)
        rows = [dict(threshold=.55, mean_application_bytes=101., ap70=.75),
                dict(threshold=.60, mean_application_bytes=80., ap70=.9)]
        result = rate_comparison(target, rows)
        self.assertEqual(result['nearest_without_policy_summary']['threshold'], .55)
        self.assertEqual(result['rate_status'], 'NEAR_RATE')
        self.assertAlmostEqual(result['ap70_change_pp'], -5.)

    def test_large_rate_difference_cannot_be_called_matched(self):
        target = dict(mean_application_bytes=100., ap70=.8)
        result = rate_comparison(target, [dict(threshold=.7, mean_application_bytes=70., ap70=.7)])
        self.assertEqual(result['rate_status'], 'NOT_RATE_MATCHED')
        with self.assertRaises(ValueError):
            rate_comparison(target, [dict(threshold=.7, mean_application_bytes=float('nan'), ap70=.7)])

    def test_reference_guards_inputs_gt_precision_and_cost(self):
        anchor = dict(threshold=.5, frames=1980, gt_sha256='gt', ap30=.95, ap50=.9, ap70=.8,
                      mean_application_bytes=117465., mean_feedback_bytes=11184., selected_fraction=.5742)
        ref = dict(sample_indices=[1, 2], processed_lidar_sha256='input', results={'semantic_increment': dict(anchor)})
        self.assertEqual(reference_errors(ref, [1, 2], 'input', [anchor]), [])
        self.assertIn('processed_lidar_sha256', reference_errors(ref, [1, 2], 'changed', [anchor]))
        for key in ('ap70', 'mean_application_bytes', 'gt_sha256'):
            changed = dict(anchor)
            changed[key] = 'different' if key == 'gt_sha256' else changed[key]+.1
            self.assertTrue(reference_errors(ref, [1, 2], 'input', [changed]))

    def test_threshold_only_changes_masks_preserves_weights_feedback_and_anchor(self):
        _, template, fa, fb = fixture()
        codec = SenderOnlyPolicyCodec(template.cfg, dict(template.settings)).eval()
        codec.load_state_dict(template.state_dict(), strict=True)
        # Exercise partial masks around thresholds, not an all-selected fixture.
        with torch.no_grad():
            for policy in codec.policies:
                policy.net[-1].bias.fill_(.3)
                policy.net[-1].weight.mul_(300.)
        before = copy.deepcopy(codec.state_dict())
        outputs, masks, ledgers = {}, {}, {}
        with torch.no_grad():
            for threshold in THRESHOLDS:
                codec.settings['threshold'] = threshold
                outputs[threshold] = [x.clone() for x in codec(fa, fb, torch.eye(4))]
                masks[threshold] = [x.clone() for x in codec.last_masks]
                ledgers[threshold] = copy.deepcopy(codec.last_ledger)
            codec.settings['threshold'] = .5
            repeated = codec(fa, fb, torch.eye(4))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(outputs[.5], repeated)))
        self.assertEqual(codec.last_ledger, ledgers[.5])
        for lower, higher in zip(THRESHOLDS, THRESHOLDS[1:]):
            self.assertTrue(all(bool((hi <= lo).all()) for lo, hi in zip(masks[lower], masks[higher])))
            self.assertEqual(ledgers[lower]['by_kind']['summary'], ledgers[higher]['by_kind']['summary'])
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(masks[.5], masks[.7])))
        self.assertTrue(all(torch.equal(value, codec.state_dict()[key]) for key, value in before.items()))


if __name__ == '__main__':
    unittest.main()
