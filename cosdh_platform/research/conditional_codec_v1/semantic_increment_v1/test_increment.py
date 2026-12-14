"""Synthetic CPU tests for sparse transmission and task-trained selection."""
from copy import deepcopy
import inspect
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
from test_phase1 import original_loss
from increment_codec import SemanticIncrementCodec
from sparse_wire import pack_sparse, unpack_sparse, HEADER

torch.set_num_threads(1)


def fixture():
    cfg = dict(channels=[8, 12, 16], conditional_latents=[2, 2, 2], independent_latents=[2, 2, 3],
        summary_channels=2, summary_stride=2, hidden_channels=16, total_application_budget_bytes=4096)
    settings = dict(policy_hidden=8, initial_bias=2., threshold=.5)
    torch.manual_seed(303)
    old = PairCodec(cfg, 'conditional').eval()
    new = SemanticIncrementCodec(cfg, settings)
    new.load_dense_checkpoint(dict(mode='conditional', config=cfg, codec=old.state_dict()))
    sizes = [(8, 12), (4, 6), (2, 3)]
    fa = [torch.randn(1, c, h, w) for c, (h, w) in zip(cfg['channels'], sizes)]
    fb = [torch.rand_like(x) * .01 for x in fa]
    return old, new, fa, fb


class Tests(unittest.TestCase):
    def test_sparse_messages_transmit_only_selected_vectors(self):
        codes = np.arange(3*4*5, dtype=np.uint8).reshape(1, 3, 4, 5)
        for mode in ('empty', 'partial', 'dense'):
            mask = np.zeros((1, 1, 4, 5), dtype=bool)
            if mode == 'partial':
                mask.reshape(-1)[[1, 3, 11]] = True
            elif mode == 'dense':
                mask[:] = True
            msg = pack_sparse(codes, mask, 1)
            received, received_mask = unpack_sparse(msg, codes.shape, 1)
            np.testing.assert_array_equal(received_mask, mask)
            np.testing.assert_array_equal(received[0].reshape(3, -1)[:, mask.reshape(-1)], codes[0].reshape(3, -1)[:, mask.reshape(-1)])
            self.assertTrue(np.all(received[0].reshape(3, -1)[:, ~mask.reshape(-1)] == 0))
            expected = 32 + int(mask.sum()) * 3 + (3 if mode == 'partial' else 0)
            self.assertEqual(len(msg), expected)

    def test_bad_crc_lengths_shapes_and_scale_are_rejected(self):
        codes = np.ones((1, 2, 3, 4), dtype=np.uint8)
        mask = np.zeros((1, 1, 3, 4), dtype=bool)
        mask.reshape(-1)[0] = True
        message = pack_sparse(codes, mask, 0)
        for broken in (message[:10], message[:-1], message[:-1] + bytes([message[-1]^1])):
            with self.assertRaises(ValueError):
                unpack_sparse(broken, codes.shape, 0)
        with self.assertRaises(ValueError):
            unpack_sparse(message, (1, 2, 4, 3), 0)
        with self.assertRaises(ValueError):
            unpack_sparse(message, codes.shape, 1)

    def test_dense_sparse_format_matches_original_codec_forward_bitwise(self):
        old, new, fa, fb = fixture()
        new.eval()
        new.selection_mode = 'dense'
        with torch.no_grad():
            a = old(fa, fb, torch.eye(4))
            b = new(fa, fb, torch.eye(4))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        self.assertEqual(new.last_ledger['total_application_bytes'], old.last_ledger['message_bytes'])
        self.assertEqual(new.last_ledger['application_padding_bytes'], 0)

    def test_no_selected_data_returns_exact_local_features(self):
        _, new, fa, fb = fixture()
        fb = [x-.005 for x in fb]  # Include negative values to check a true fallback.
        new.eval()
        new.selection_mode = 'none'
        with torch.no_grad():
            fused = new(fa, fb, torch.eye(4))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(fused, fb)))
        self.assertEqual(sum(x['selected'] for x in new.last_ledger['scales']), 0)
        self.assertEqual(new.last_ledger['by_kind']['feature'], 3*HEADER.size)
        self.assertGreater(new.last_ledger['by_kind']['summary'], 0)

    def test_task_and_rate_gradients_reach_selector_only(self):
        _, new, fa, fb = fixture()
        frozen = {k: v.clone() for k, v in new.state_dict().items() if not k.startswith('policies.')}
        policy_before = deepcopy(new.policies.state_dict())
        new.train()
        fused = new(fa, fb, torch.eye(4))
        channels = sum(x.shape[1] for x in fused)
        heads = nn.ModuleDict({k: nn.Conv2d(channels, n, 1) for k, n in [('cls_preds', 2), ('reg_preds', 14), ('dir_preds', 4)]})
        for p in heads.parameters():
            p.requires_grad = False
        features = torch.cat([F.interpolate(x, size=(8, 12), mode='bilinear', align_corners=False) for x in fused], 1)
        predictions = {k: layer(features) for k, layer in heads.items()}
        targets = dict(pos_equal_one=torch.ones(1, 8, 12, 2), neg_equal_one=torch.zeros(1, 8, 12, 2), targets=torch.zeros(1, 8, 12, 14))
        detection = original_loss()(predictions, targets)
        parameters = list(new.policies.parameters())
        for component in (detection, new.last_soft_rate):
            gradients = torch.autograd.grad(component, parameters, retain_graph=True)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)
        optimizer = torch.optim.Adam(parameters, lr=.001)
        optimizer.zero_grad()
        (detection + .05*new.last_soft_rate).backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(v, policy_before[k]) for k, v in new.policies.state_dict().items()))
        for key, value in frozen.items():
            self.assertTrue(torch.equal(value, new.state_dict()[key]))
        self.assertTrue(all(p.grad is None for group in (new.encoders, new.decoders, new.summaries) for p in group.parameters()))

    def test_sender_interface_has_no_complete_receiver_or_gt(self):
        signature = inspect.signature(SemanticIncrementCodec.sender_selected_messages)
        self.assertEqual(list(signature.parameters), ['self', 'sender', 'received_summaries', 'ledger'])

    def test_full_resolution_cost_counts_bitmap_feedback_and_empty_headers(self):
        shapes = [(4, 96, 352), (8, 48, 176), (16, 24, 88)]
        total = {}
        for variant in ('dense', 'half', 'empty'):
            size = 11184 + 96  # Paid feedback and pose; no application padding.
            for scale, (channels, height, width) in enumerate(shapes):
                codes = np.zeros((1, channels, height, width), dtype=np.uint8)
                mask = np.zeros((1, 1, height, width), dtype=bool)
                if variant == 'dense':
                    mask[:] = True
                elif variant == 'half':
                    mask.reshape(-1)[::2] = True
                size += len(pack_sparse(codes, mask, scale))
            total[variant] = size
        self.assertEqual(total, dict(dense=247920, half=135192, empty=11376))

    def test_sparse_training_forward_equals_inference_forward(self):
        _, new, fa, fb = fixture()
        # Fixed alternating selection exercises genuinely missing positions.
        def alternating(feature, summary):
            logits = feature.new_full((1, 1, *feature.shape[-2:]), -2.)
            logits[..., ::2] = 2.
            return logits
        for policy in new.policies:
            policy.forward = alternating
        new.train()
        training = new(fa, fb, torch.eye(4))
        paid = new.last_ledger
        new.eval()
        with torch.no_grad():
            inference = new(fa, fb, torch.eye(4))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(training, inference)))
        self.assertEqual(paid, new.last_ledger)


if __name__ == '__main__':
    unittest.main(verbosity=2)
