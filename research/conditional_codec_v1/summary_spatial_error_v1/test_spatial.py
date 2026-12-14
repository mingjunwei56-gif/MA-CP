import copy
import math
import unittest

import torch

from spatial_error import draw_error, warp_summary, mask_difference
from error_codec import SummaryErrorCodec
from joint_codec import JointCodec
from codec import PairCodec
from run_error import check_zero_reference

torch.set_num_threads(1)
ZERO = dict(dx_m=0., dy_m=0., yaw_deg=0.)


def fixture():
    config = dict(channels=[8, 12, 16], conditional_latents=[2, 2, 2], independent_latents=[2, 2, 3],
        summary_channels=2, summary_stride=2, hidden_channels=16, total_application_budget_bytes=4096)
    settings = dict(initial_bias=0., threshold=.5)
    torch.manual_seed(303)
    original = PairCodec(config, 'conditional').eval()
    clean = JointCodec(config, settings, 'separate').eval()
    clean.load_warm_start(dict(mode='conditional', config=config, codec=original.state_dict()))
    model = SummaryErrorCodec(config, settings, [-12., -8., 12., 8.]).eval()
    model.load_state_dict(clean.state_dict(), strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    fa = [torch.randn(1, c, h, w) for c, (h, w) in zip(config['channels'], [(16, 24), (8, 12), (4, 6)])]
    fb = [torch.rand_like(value)*.1 for value in fa]
    return clean, model, fa, fb


class Tests(unittest.TestCase):
    def test_zero_is_bitwise_identity_and_returns_same_tensor(self):
        summary = torch.randn(1, 4, 24, 88)
        value, audit = warp_summary(summary, [-140.8, -38.4, 140.8, 38.4], ZERO)
        self.assertIs(value, summary)
        self.assertEqual(audit['changed_values'], 0)
        self.assertEqual(audit['coverage_deficit_sum'], 0.)

    def test_translation_sign_metric_spacing_and_no_wrap(self):
        q = torch.zeros(1, 1, 9, 9, dtype=torch.float64)
        q[0, 0, 4, 4] = 1.
        shifted, _ = warp_summary(q, [-4.5, -4.5, 4.5, 4.5], dict(dx_m=1., dy_m=2., yaw_deg=0.))
        expected = torch.zeros_like(q)
        expected[0, 0, 6, 5] = 1.
        torch.testing.assert_close(shifted, expected, rtol=0, atol=1e-14)
        half, _ = warp_summary(q, [-4.5, -4.5, 4.5, 4.5], dict(dx_m=.5, dy_m=0., yaw_deg=0.))
        self.assertAlmostEqual(float(half[0, 0, 4, 4]), .5)
        self.assertAlmostEqual(float(half[0, 0, 4, 5]), .5)
        outside, audit = warp_summary(q, [-4.5, -4.5, 4.5, 4.5], dict(dx_m=100., dy_m=0., yaw_deg=0.))
        self.assertEqual(float(outside.abs().sum()), 0.)
        self.assertEqual(audit['out_of_bounds_cells'], 81)
        self.assertEqual(audit['coverage_deficit_sum'], 81.)

    def test_rotation_about_metric_origin_including_asymmetric_roi(self):
        # ROI centers: x=-4..4, y=-2..6. Ego origin is NOT image center.
        q = torch.zeros(1, 1, 9, 9, dtype=torch.float64)
        q[0, 0, 2, 6] = 1.  # x=2,y=0
        output, _ = warp_summary(q, [-4.5, -2.5, 4.5, 6.5], dict(dx_m=0., dy_m=0., yaw_deg=90.))
        self.assertAlmostEqual(float(output[0, 0, 4, 4]), 1.)  # x=0,y=2
        self.assertAlmostEqual(float(output.sum()), 1.)

    def test_draws_reproducible_common_levels_and_do_not_consume_global_rng(self):
        before = torch.get_rng_state().clone()
        small = draw_error(303, 17, .2, .2)
        large = draw_error(303, 17, 1., 1.)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(small, draw_error(303, 17, .2, .2))
        self.assertNotEqual(small, draw_error(303, 18, .2, .2))
        for key in small:
            self.assertAlmostEqual(small[key]*5, large[key])
        self.assertEqual(draw_error(303, 17, 0., 0.), ZERO)
        with self.assertRaises(ValueError):
            draw_error(303, 17, -.1, 0.)

    def test_same_metric_error_across_scales(self):
        fine = torch.zeros(1, 1, 8, 16, dtype=torch.float64)
        coarse = torch.zeros(1, 1, 4, 8, dtype=torch.float64)
        fine[0, 0, 3, 5] = 1.
        coarse[0, 0, 1, 2] = 1.
        error = dict(dx_m=2., dy_m=0., yaw_deg=0.)
        a, _ = warp_summary(fine, [0., 0., 16., 8.], error)
        b, _ = warp_summary(coarse, [0., 0., 16., 8.], error)
        self.assertAlmostEqual(float(a[0, 0, 3, 7]), 1.)
        self.assertAlmostEqual(float(b[0, 0, 1, 3]), 1.)

    def test_codec_zero_matches_original_and_nonzero_only_changes_sender_summary(self):
        clean, model, fa, fb = fixture()
        before = copy.deepcopy(model.state_dict())
        local_before = [x.clone() for x in fb]
        sender_before = [x.clone() for x in fa]
        captured = []
        handles = [encoder.register_forward_pre_hook(lambda module, args: captured.append(args[1].clone())) for encoder in model.encoders]
        decoder_context = []
        handles += [decoder.register_forward_pre_hook(lambda module, args: decoder_context.append(args[1].clone())) for decoder in model.decoders]
        with torch.no_grad():
            expected = clean(fa, fb, torch.eye(4))
            actual = model(fa, fb, torch.eye(4))
            original_summary = list(captured)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, actual)))
            self.assertEqual(clean.last_ledger, model.last_ledger)
            baseline_ledger = copy.deepcopy(model.last_ledger)
            captured.clear()
            decoder_context.clear()
            model.error = dict(dx_m=.7, dy_m=-.3, yaw_deg=1.)
            model(fa, fb, torch.eye(4))
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(original_summary, captured)))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(fb, decoder_context)))
            self.assertEqual(baseline_ledger['by_kind']['summary'], model.last_ledger['by_kind']['summary'])
            self.assertEqual(baseline_ledger['by_kind']['pose'], model.last_ledger['by_kind']['pose'])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(fb, local_before)))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(fa, sender_before)))
            self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            for old, new, audit in zip(original_summary, captured, model.summary_audit):
                wanted, _ = warp_summary(old, model.bounds, model.error)
                self.assertTrue(torch.equal(wanted, new))
                self.assertGreater(audit['changed_values'], 0)
        for handle in handles:
            handle.remove()

    def test_reference_failure_not_silently_accepted_and_mask_stats(self):
        row = dict(frames=2, gt_sha256='abc', ap30=.9, ap50=.8, ap70=.7,
            mean_application_bytes=100., mean_feedback_bytes=20., selected_fraction=.1)
        old = dict(sample_indices=[1, 3], processed_lidar_sha256='input', results={'separate_0.50': row})
        self.assertEqual(check_zero_reference(old, row, [1, 3], 'input', False), [])
        changed = dict(row, ap70=.7001)
        self.assertIn('zero:ap70', check_zero_reference(old, changed, [1, 3], 'input', False))
        self.assertIn('full_inputs', check_zero_reference(old, row, [1, 3], 'other', False))
        self.assertEqual(check_zero_reference(old, row, [1], 'partial', True), [])
        self.assertIn('eligible_indices', check_zero_reference(old, row, [3], 'partial', True))
        a = [torch.tensor([[[[0., 1., 1.]]]])]
        b = [torch.tensor([[[[1., 1., 0.]]]])]
        self.assertEqual(mask_difference(a, b), dict(flipped=2, intersection=1, union=3, cells=3))


if __name__ == '__main__':
    unittest.main()
