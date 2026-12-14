"""CPU checks for the new budget point; synthetic tests are not AP evidence."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from codec import PairCodec
from wire import CommunicationAccounting, pack
from test_phase1 import original_loss
from run_study import allocation, compare_results, SHAPES, MODES

torch.set_num_threads(1)


def config():
    return json.loads((HERE / 'config.json').read_text(encoding='utf-8'))


def records():
    path = HERE / 'reference_fixture.json'
    high = json.loads(path.read_text(encoding='utf-8'))
    low = deepcopy(high)
    for mode in MODES:
        low[mode]['mean_application_bytes'] = 130000.0
    return high, low


class Tests(unittest.TestCase):
    def test_actual_packed_bytes_match_plan_and_budget(self):
        cfg = config()
        expected = allocation(cfg)
        for mode in MODES:
            ledger = CommunicationAccounting(cfg['total_application_budget_bytes'])
            ledger.add('pose', pack(np.eye(4, dtype=np.float32), 'pose'))
            channels = cfg['conditional_latents'] if mode == 'conditional' else cfg['independent_latents']
            for scale, (c, (h, w)) in enumerate(zip(channels, SHAPES)):
                ledger.add('feature', pack(np.zeros((1, c, h, w), dtype=np.uint8), 'feature', scale))
                if mode == 'conditional':
                    ledger.add('summary', pack(np.zeros((1, 4, (h + 3) // 4, (w + 3) // 4), dtype=np.uint8), 'summary', scale))
            actual = ledger.finish()
            self.assertEqual(actual['message_bytes'], expected[mode]['nonpadding_bytes'])
            self.assertEqual(actual['transmitted_application_bytes'], 130000)
            self.assertEqual(actual['by_kind'].get('summary', 0), expected[mode]['feedback_including_headers_bytes'])
        self.assertEqual(expected['independent']['nonpadding_bytes'], 129024)
        self.assertEqual(expected['conditional']['nonpadding_bytes'], 129648)
        self.assertEqual(expected['conditional']['feedback_including_headers_bytes'], 11184)

    def test_only_declared_capacity_and_budget_change(self):
        old = json.loads((HERE.parent / 'one_epoch/config.json').read_text(encoding='utf-8'))
        changed = {k for k in old.keys() | config().keys() if old.get(k) != config().get(k)}
        self.assertEqual(changed, {'conditional_latents', 'independent_latents', 'total_application_budget_bytes'})
        self.assertEqual(config()['epochs'], 1)
        self.assertEqual(config()['seed'], 303)

    def test_cross_budget_report_does_not_confuse_ap_and_bytes(self):
        high, low = records()  # Synthetic low-budget AP fixture, not measured performance.
        low['conditional']['ap70'] = high['independent']['ap70'] - .01
        result = compare_results(high, low)
        row = result['results']['conditional']
        self.assertAlmostEqual(row['budget_reduction_fraction'], .48)
        self.assertFalse(row['reaches_high_independent_ap70'])
        self.assertAlmostEqual(row['low_ap70_minus_high_independent_pp'], -1)

    def test_mismatched_samples_and_reference_ap_are_rejected(self):
        high, low = records()
        for field, value in [('frames', 1979), ('gt_sha256', 'wrong'), ('ap70', .2)]:
            broken = deepcopy(low)
            broken['ego'][field] = value
            with self.assertRaises(ValueError):
                compare_results(high, broken)

    def test_unexpected_paid_budget_is_rejected(self):
        high, low = records()
        low['conditional']['mean_application_bytes'] = 129648
        with self.assertRaises(ValueError):
            compare_results(high, low)

    def test_new_bottleneck_has_original_task_loss_gradient(self):
        cfg = config()
        criterion = original_loss()
        targets = dict(pos_equal_one=torch.ones(1, 8, 12, 2), neg_equal_one=torch.zeros(1, 8, 12, 2),
                       targets=torch.zeros(1, 8, 12, 14))
        for mode in MODES:
            torch.manual_seed(303)
            codec = PairCodec(cfg, mode)
            shapes = [(8, 12), (4, 6), (2, 3)]
            sender = [torch.randn(1, c, h, w) for c, (h, w) in zip(cfg['channels'], shapes)]
            receiver = [torch.rand_like(x) * .05 for x in sender]
            heads = nn.ModuleDict({k: nn.Conv2d(sum(cfg['channels']), n, 1)
                                   for k, n in [('cls_preds', 2), ('reg_preds', 14), ('dir_preds', 4)]})
            for p in heads.parameters():
                p.requires_grad = False
            fused = codec(sender, receiver, torch.eye(4))
            decoded = torch.cat([F.interpolate(x, size=(8, 12), mode='bilinear', align_corners=False) for x in fused], 1)
            loss = criterion({k: layer(decoded) for k, layer in heads.items()}, targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            groups = [codec.encoders, codec.decoders] + ([codec.summaries] if mode == 'conditional' else [])
            for group in groups:
                gradients = [p.grad for p in group.parameters() if p.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)
            self.assertTrue(all(p.grad is None for p in heads.parameters()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
