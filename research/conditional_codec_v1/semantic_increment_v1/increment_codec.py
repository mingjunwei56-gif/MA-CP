"""Task-trained spatial selection around the existing frozen conditional codec."""
from pathlib import Path
import sys
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from codec import PairCodec
from wire import pack
from sparse_wire import pack_sparse, unpack_sparse


class VariableAccounting:
    def __init__(self):
        self.messages = []

    def add(self, kind, message):
        self.messages.append((kind, bytes(message)))

    def finish(self):
        by_kind = {}
        for kind, message in self.messages:
            by_kind[kind] = by_kind.get(kind, 0) + len(message)
        return dict(total_application_bytes=sum(by_kind.values()), by_kind=by_kind,
                    messages=len(self.messages), application_padding_bytes=0,
                    scope='Actual SPI1/TC01 bytes: selected vectors, bitmap when needed, headers, summary feedback and pose. No application padding, UDP/IP, radio, ACK or temporal-cache saving.')


class SelectionPolicy(nn.Module):
    def __init__(self, channels, qchannels, hidden, initial_bias):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels + qchannels, hidden, 1), nn.ReLU(),
                                 nn.Conv2d(hidden, 1, 3, padding=1))
        nn.init.normal_(self.net[-1].weight, std=.001)
        nn.init.constant_(self.net[-1].bias, initial_bias)

    def forward(self, sender, received_summary):
        summary = F.interpolate(received_summary, size=sender.shape[-2:], mode='bilinear', align_corners=False)
        return self.net(torch.cat([sender, summary], dim=1))


class SemanticIncrementCodec(PairCodec):
    def __init__(self, config, settings):
        super().__init__(config, 'conditional')
        self.settings = settings
        self.policies = nn.ModuleList(SelectionPolicy(c, config['summary_channels'],
            settings['policy_hidden'], settings['initial_bias']) for c in config['channels'])
        for group in (self.summaries, self.encoders, self.decoders):
            for parameter in group.parameters():
                parameter.requires_grad = False
        self.selection_mode = 'learned'
        self.last_soft_rate = None
        self.last_masks = []

    def load_dense_checkpoint(self, state):
        if state['mode'] != 'conditional' or state['config'] != self.cfg:
            raise ValueError('Warm-start configuration differs')
        missing, unexpected = self.load_state_dict(state['codec'], strict=False)
        expected = {f'policies.{key}' for key in self.policies.state_dict()}
        if set(missing) != expected or unexpected:
            raise ValueError('Unexpected warm-start keys')

    def sender_selected_messages(self, sender, received_summaries, ledger):
        """Sender endpoint receives F_A and delivered Q_B; never complete F_B."""
        restored = []
        masks = []
        selected_counts = []
        expected_values = []
        full_values = 0
        bitmap_overhead = 0
        for scale, (encoder, policy, feature, summary) in enumerate(zip(self.encoders, self.policies, sender, received_summaries)):
            z = encoder(feature, summary)
            if not torch.isfinite(z).all() or z.detach().abs().max() > 1.000001:
                raise ValueError('Invalid bounded latent')
            probability = policy(feature, summary).sigmoid()
            if self.selection_mode == 'dense':
                hard = torch.ones_like(probability)
            elif self.selection_mode == 'none':
                hard = torch.zeros_like(probability)
            elif self.selection_mode == 'learned':
                hard = (probability >= self.settings['threshold']).to(probability)
            else:
                raise ValueError(self.selection_mode)
            codes = torch.round((z.detach() + 1) * 127.5).clamp(0, 255).to(torch.uint8)
            message = pack_sparse(codes.cpu().numpy(), hard.detach().cpu().numpy().astype(bool), scale)
            delivered_codes, delivered_mask = unpack_sparse(message, z.shape, scale)
            received_mask = torch.from_numpy(delivered_mask.copy()).to(z)
            received_z = (torch.from_numpy(delivered_codes).to(z) / 127.5 - 1) * received_mask
            ledger.add('feature', message)
            if self.training and self.selection_mode == 'learned':
                # Training surrogate only. Forward remains EXACTLY the received sparse message.
                # Unsent local codes occur only in the backward estimator for opening a gate.
                gate = hard + (probability - probability.detach())
                quantized_local = codes.to(z.dtype) / 127.5 - 1
                proxy = quantized_local * gate
                received_z = received_z + (proxy - proxy.detach())
                received_mask = received_mask + (gate - gate.detach())
            restored.append(received_z)
            masks.append(received_mask)
            count = int(delivered_mask.sum())
            selected_counts.append(dict(selected=count, total=delivered_mask.size,
                                        serialized_bytes=len(message)))
            expected_values.append(probability.sum() * z.shape[1])
            full_values += z.numel()
            bitmap_overhead += math.ceil(hard.numel() / 8)
        self.last_masks = masks
        # Bitmap overhead is a constant upper-bound surrogate: EMPTY/DENSE omit
        # bitmap on the actual wire. Only sum(p*C) contributes selection gradients.
        feedback_pose_headers = sum(len(m) for k, m in ledger.messages if k != 'feature') + 32 * len(sender)
        self.last_soft_rate = (sum(expected_values) + feedback_pose_headers + bitmap_overhead) / (full_values + feedback_pose_headers)
        return restored, masks, selected_counts

    def forward(self, sender, receiver, pose):
        if len(sender) != len(self.encoders) or len(receiver) != len(sender):
            raise ValueError('Scale count')
        if any(a.shape != b.shape or a.shape[0] != 1 for a, b in zip(sender, receiver)):
            raise ValueError('Aligned single directed pair required')
        ledger = VariableAccounting()
        ledger.add('pose', pack(pose.detach().cpu().numpy().astype('<f4'), 'pose'))
        summaries = self.receiver_feedback(receiver, ledger)
        received, masks, counts = self.sender_selected_messages(sender, summaries, ledger)
        fused = []
        for decoder, z, local, mask in zip(self.decoders, received, receiver, masks):
            remote = decoder(z, local)
            # Two 3x3 decoder layers: remote influence can extend two cells.
            # Empty selection must fall back EXACTLY to local features, not a
            # learned decoder bias/context contribution pretending to be remote.
            support = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
            candidate = torch.maximum(local, remote * support)
            fused.append(torch.where(support.detach() > 0, candidate, local))
        self.last_ledger = ledger.finish()
        self.last_ledger['scales'] = counts
        return fused
