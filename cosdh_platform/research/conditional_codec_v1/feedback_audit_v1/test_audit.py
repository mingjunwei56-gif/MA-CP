"""CPU protocol/route tests; synthetic features do not establish detection AP."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_codec import AuditedConditionalCodec, VARIANTS, transform_codes, code_difference
from codec import PairCodec
from wire import pack, unpack

torch.set_num_threads(1)


def inputs():
    generator = torch.Generator().manual_seed(303)
    channels, sizes = [8, 12, 16], [(8, 12), (4, 6), (2, 4)]
    sender = [torch.rand(1, c, h, w, generator=generator) for c, (h, w) in zip(channels, sizes)]
    receiver = [torch.rand(1, c, h, w, generator=generator) for c, (h, w) in zip(channels, sizes)]
    config = dict(channels=channels, conditional_latents=[2, 2, 2], independent_latents=[2, 2, 3],
                  summary_channels=2, summary_stride=2, hidden_channels=16, seed=303,
                  total_application_budget_bytes=4096)
    return config, sender, receiver


class Tests(unittest.TestCase):
    def test_constant_is_a_real_transmitted_quantizer_code(self):
        source = np.arange(96, dtype=np.uint8).reshape(1, 2, 6, 8)
        changed = transform_codes(source, 'constant_128', 303, 0, 0)
        self.assertTrue(np.all(changed == 128))
        restored = unpack(pack(changed, 'summary'), 'summary')
        value = restored.astype(np.float64) / 127.5 - 1
        np.testing.assert_allclose(value, 1 / 255, atol=1e-15)
        self.assertEqual(source[0, 0, 0, 0], 0)

    def test_spatial_shuffle_preserves_channels_histograms_and_is_reproducible(self):
        source = np.arange(96, dtype=np.uint8).reshape(1, 2, 6, 8)
        a = transform_codes(source, 'spatial_shuffle', 303, 4, 0)
        b = transform_codes(source, 'spatial_shuffle', 303, 4, 0)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.sort(a.reshape(2, -1)), np.sort(source.reshape(2, -1)))
        self.assertGreater(np.count_nonzero(a != source), 0)
        # One spatial permutation is shared across channels, preserving channel vectors.
        np.testing.assert_array_equal(a[:, 1].astype(int) - a[:, 0], np.full((1, 6, 8), 48))

    def test_normal_path_matches_original_codec_bitwise_and_accounting(self):
        config, sender, receiver = inputs()
        torch.manual_seed(303)
        original = PairCodec(config, 'conditional').eval()
        audit = AuditedConditionalCodec(config).eval()
        audit.load_state_dict(original.state_dict(), strict=True)
        with torch.no_grad():
            expected = original(sender, receiver, torch.eye(4))
            actual = audit(sender, receiver, torch.eye(4))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, expected)))
        self.assertEqual(original.last_ledger, audit.last_ledger)

    def test_all_variants_keep_feedback_paid_weights_and_inputs_unchanged(self):
        config, sender, receiver = inputs()
        torch.manual_seed(303)
        audit = AuditedConditionalCodec(config).eval()
        before = deepcopy(audit.state_dict())
        local_before = [x.clone() for x in receiver]
        remote_before = [x.clone() for x in sender]
        ledgers = []
        with torch.no_grad():
            for variant in VARIANTS:
                audit.feedback_variant = variant
                audit(sender, receiver, torch.eye(4))
                ledgers.append(deepcopy(audit.last_ledger))
                self.assertGreater(audit.last_ledger['by_kind']['summary'], 0)
                self.assertEqual(audit.last_ledger['transmitted_application_bytes'], 4096)
        self.assertTrue(all(x == ledgers[0] for x in ledgers))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in audit.state_dict().items()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(local_before, receiver)))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(remote_before, sender)))

    def test_code_metrics_count_changed_symbols_not_float_noise(self):
        a = [np.array([0, 1, 2, 3], dtype=np.uint8)]
        b = [np.array([0, 4, 2, 5], dtype=np.uint8)]
        self.assertEqual(code_difference(a, b), dict(different_codes=2, total_codes=4, fraction=.5))
        with self.assertRaises(ValueError):
            code_difference(a, [np.array([0], dtype=np.uint8)])

    def test_training_is_rejected(self):
        config, sender, receiver = inputs()
        with self.assertRaises(RuntimeError):
            AuditedConditionalCodec(config).train()(sender, receiver, torch.eye(4))


if __name__ == '__main__':
    unittest.main(verbosity=2)
