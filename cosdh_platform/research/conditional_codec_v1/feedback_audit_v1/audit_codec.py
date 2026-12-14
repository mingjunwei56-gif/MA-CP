"""Frozen-checkpoint feedback interventions, never training a new codec."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from codec import PairCodec
from wire import pack, unpack, quantized_roundtrip

VARIANTS = ('normal', 'constant_128', 'spatial_shuffle')


def transform_codes(codes, variant, seed, frame_index, scale):
    """Replace receiver-emitted quantized summary, preserving shape and bytes."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    if codes.dtype != np.uint8 or codes.ndim != 4 or codes.shape[0] != 1:
        raise ValueError('Expected one uint8 receiver summary')
    if variant == 'constant_128':
        # Zero is not exactly representable by this 8-bit quantizer.
        # Code128 decodes to +1/255, not to an artificial exact FP32 zero.
        return np.full_like(codes, 128)
    if variant == 'spatial_shuffle':
        generator = np.random.default_rng(np.random.SeedSequence([seed, frame_index, scale]))
        order = generator.permutation(codes.shape[-2] * codes.shape[-1])
        return codes.reshape(1, codes.shape[1], -1)[..., order].reshape(codes.shape).copy()
    return codes.copy()


def code_difference(actual, reference):
    if len(actual) != len(reference):
        raise ValueError('Scale mismatch')
    different = total = 0
    for a, b in zip(actual, reference):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('Code shape/dtype mismatch')
        different += int(np.count_nonzero(a != b))
        total += a.size
    return dict(different_codes=different, total_codes=total,
                fraction=different / total if total else 0.0)


class AuditedConditionalCodec(PairCodec):
    def __init__(self, config):
        super().__init__(config, 'conditional')
        self.feedback_variant = 'normal'
        self.frame_index = 0
        self.summary_codes = []
        self.feature_codes = []

    def receiver_feedback(self, receiver, ledger):
        if self.training:
            raise RuntimeError('Feedback audit is evaluation-only')
        received = []
        self.summary_codes = []
        for scale, (net, feature) in enumerate(zip(self.summaries, receiver)):
            _, original_message = quantized_roundtrip(net(feature), 'summary', scale, False)
            original_codes = unpack(original_message, 'summary', scale)
            codes = transform_codes(original_codes, self.feedback_variant,
                                    self.cfg['seed'], self.frame_index, scale)
            message = pack(codes, 'summary', scale)
            decoded_codes = unpack(message, 'summary', scale)
            # Sender sees only the delivered summary, never the unmodified one.
            received.append(torch.from_numpy(decoded_codes).to(feature) / 127.5 - 1)
            ledger.add('summary', message)
            self.summary_codes.append(decoded_codes)
        return received

    def sender_messages(self, sender, received_summaries, ledger):
        received = super().sender_messages(sender, received_summaries, ledger)
        feature_messages = [message for kind, message in ledger.messages if kind == 'feature']
        self.feature_codes = [unpack(message, 'feature', scale)
                              for scale, message in enumerate(feature_messages)]
        return received
