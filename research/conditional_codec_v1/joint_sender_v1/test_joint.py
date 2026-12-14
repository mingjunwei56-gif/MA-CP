import copy
import sys
import unittest
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from joint_codec import JointCodec, sparse_roundtrip, task_gradient_audit
from codec import PairCodec
from test_phase1 import original_loss
from sparse_wire import unpack_sparse
from evaluation_repro import tensor_mapping_hash
from run_joint import train_epoch

torch.set_num_threads(1)


def fixture():
    config = dict(channels=[8, 12, 16], conditional_latents=[2, 2, 2], independent_latents=[2, 2, 3],
                  summary_channels=2, summary_stride=2, hidden_channels=16, total_application_budget_bytes=4096)
    settings = dict(initial_bias=2., threshold=.5)
    torch.manual_seed(303)
    original = PairCodec(config, 'conditional').eval()
    state = dict(mode='conditional', config=config, codec=original.state_dict())
    models = {}
    for architecture in ('separate', 'shared'):
        torch.manual_seed(404)
        model = JointCodec(config, settings, architecture)
        model.load_warm_start(state)
        models[architecture] = model
    fa = [torch.randn(1, channels, h, w) for channels, (h, w) in zip(config['channels'], [(8, 12), (4, 6), (2, 3)])]
    fb = [torch.rand_like(x)*.01 for x in fa]
    return original, models, fa, fb


def task_loss(fused):
    feature = torch.cat([F.interpolate(x, size=(8, 12), mode='bilinear', align_corners=False) for x in fused], 1)
    heads = nn.ModuleDict({name: nn.Conv2d(feature.shape[1], channels, 1) for name, channels in [('cls_preds', 2), ('reg_preds', 14), ('dir_preds', 4)]})
    for parameter in heads.parameters():
        parameter.requires_grad_(False)
    predictions = {name: layer(feature) for name, layer in heads.items()}
    labels = dict(pos_equal_one=torch.ones(1, 8, 12, 2), neg_equal_one=torch.zeros(1, 8, 12, 2), targets=torch.zeros(1, 8, 12, 14))
    return original_loss()(predictions, labels), heads


class Tests(unittest.TestCase):
    def test_training_driver_preserves_perception_and_compares_inputs(self):
        _, models, fa, fb = fixture()
        labels = dict(pos_equal_one=torch.ones(1, 8, 12, 2), neg_equal_one=torch.zeros(1, 8, 12, 2), targets=torch.zeros(1, 8, 12, 14))
        class Wrapper(nn.Module):
            def __init__(self, codec):
                super().__init__()
                self.codec = codec
                self.perception = nn.ModuleDict({name: nn.Conv2d(36, channels, 1) for name, channels in [('cls_preds', 2), ('reg_preds', 14), ('dir_preds', 4)]})
                for parameter in self.perception.parameters():
                    parameter.requires_grad_(False)
            def train(self, mode=True):
                super().train(mode)
                self.perception.eval()
                return self
            def forward(self, ego):
                fused = self.codec(fa, fb, torch.eye(4))
                x = torch.cat([F.interpolate(value, size=(8, 12), mode='bilinear', align_corners=False) for value in fused], 1)
                return {name: layer(x) for name, layer in self.perception.items()}
        data = [dict(ego=dict(processed_lidar={'voxel_features': fa[0]}, label_dict=labels)) for _ in range(2)]
        fake_utils = ModuleType('opencood.tools.train_utils')
        fake_utils.to_device = lambda batch, device: batch
        fake_phase = SimpleNamespace(seed=torch.manual_seed, loader=lambda dataset, config, shuffle: dataset)
        reports = []
        with patch.dict(sys.modules, {'opencood.tools.train_utils': fake_utils}):
            for codec in models.values():
                torch.manual_seed(101)
                wrapper = Wrapper(codec)
                reports.append(train_epoch(wrapper, data, original_loss(), {'device': 'cpu'},
                    dict(learning_rate=.001, seed=303, rate_weight=.05), fake_phase, task_gradient_audit,
                    tensor_mapping_hash, limit=2))
        self.assertEqual(reports[0]['batches'], 2)
        self.assertEqual(reports[0]['training_input_and_label_sha256'], reports[1]['training_input_and_label_sha256'])

    def test_warm_start_dense_exact_and_common_initial_functions_match(self):
        original, models, fa, fb = fixture()
        outputs = []
        with torch.no_grad():
            expected = original(fa, fb, torch.eye(4))
            for model in models.values():
                model.eval()
                model.selection_mode = 'dense'
                actual = model(fa, fb, torch.eye(4))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))
                self.assertEqual(model.last_ledger['total_application_bytes'], original.last_ledger['message_bytes'])
                outputs.append(model)
            for scale, feature in enumerate(fa):
                q = torch.randn(1, original.cfg['summary_channels'], *feature.shape[-2:])
                a = outputs[0].encoders[scale](feature, q)
                b = outputs[1].encoders[scale](feature, q)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        separate, shared = models['separate'], models['shared']
        self.assertGreater(sum(p.numel() for p in separate.parameters()), sum(p.numel() for p in shared.parameters()))
        self.assertIsNot(separate.encoders[0].trunk[0].weight, separate.encoders[0].selection_trunk[0].weight)

    def test_real_sparse_forward_and_both_content_selection_gradients(self):
        z = torch.tensor([[[[.2, -.3], [.4, -.5]]]], requires_grad=True)
        probability = torch.tensor([[[[.8, .2], [.7, .1]]]], requires_grad=True)
        train_value, train_mask, message, _ = sparse_roundtrip(z, probability, .5, 0, True)
        eval_value, eval_mask, message2, _ = sparse_roundtrip(z, probability, .5, 0, False)
        self.assertEqual(message, message2)
        self.assertTrue(torch.equal(train_value, eval_value))
        self.assertTrue(torch.equal(train_mask, eval_mask))
        codes, mask = unpack_sparse(message, z.shape, 0)
        expected = (torch.from_numpy(codes).float()/127.5-1)*torch.from_numpy(mask)
        self.assertTrue(torch.equal(train_value, expected))
        train_value.sum().backward()
        self.assertTrue(torch.equal(z.grad, eval_mask))
        self.assertGreater(float(probability.grad.abs().sum()), 0)

    def test_original_detection_loss_reaches_all_new_modules_and_updates_them(self):
        for architecture in ('separate', 'shared'):
            _, models, fa, fb = fixture()
            model = models[architecture].train()
            before = {group: [p.detach().clone() for p in params] for group, params in model.gradient_groups().items()}
            fused = model(fa, fb, torch.eye(4))
            detection, frozen_heads = task_loss(fused)
            report = task_gradient_audit(detection, model.last_soft_rate, model)
            self.assertTrue(all(row['task_abs_sum'] > 0 and row['finite'] for row in report.values()))
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            optimizer.zero_grad()
            (detection+.05*model.last_soft_rate).backward()
            optimizer.step()
            for group, params in model.gradient_groups().items():
                self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before[group], params)), group)
            self.assertTrue(all(p.grad is None for p in frozen_heads.parameters()))

    def test_eval_and_training_forward_identical_and_empty_returns_ego(self):
        _, models, fa, fb = fixture()
        for model in models.values():
            model.train()
            train_output = model(fa, fb, torch.eye(4))
            train_ledger = copy.deepcopy(model.last_ledger)
            model.eval()
            with torch.no_grad():
                eval_output = model(fa, fb, torch.eye(4))
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(train_output, eval_output)))
            self.assertEqual(train_ledger, model.last_ledger)
            with torch.no_grad():
                for sender in model.encoders:
                    sender.selection_head.weight.zero_()
                    sender.selection_head.bias.fill_(-20.)
                local = [x-.005 for x in fb]
                output = model(fa, local, torch.eye(4))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(output, local)))
            self.assertEqual(model.last_ledger['by_kind']['feature'], 96)
            self.assertGreater(model.last_ledger['by_kind']['summary'], 0)


if __name__ == '__main__':
    unittest.main()
