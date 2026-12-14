"""Function-matched sender trunks, joint task/rate learning, actual SPI1 bytes."""
import copy
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'semantic_increment_v1'))
from increment_codec import SemanticIncrementCodec
from codec import PairCodec
from sparse_wire import pack_sparse, unpack_sparse


class Sender(nn.Module):
    def __init__(self, encoder, architecture, bias):
        super().__init__()
        self.architecture = architecture
        self.trunk = nn.Sequential(*list(encoder.net.children())[:4])
        self.content_head = encoder.net[4]
        if architecture == 'separate':
            self.selection_trunk = copy.deepcopy(self.trunk)
        elif architecture != 'shared':
            raise ValueError(architecture)
        self.selection_head = nn.Conv2d(self.content_head.in_channels, 1, 1)
        nn.init.normal_(self.selection_head.weight, std=.001)
        nn.init.constant_(self.selection_head.bias, bias)

    def forward(self, feature, summary):
        summary = F.interpolate(summary, size=feature.shape[-2:], mode='bilinear', align_corners=False)
        conditioned = torch.cat([feature, summary], dim=1)
        representation = self.trunk(conditioned)
        selection_representation = self.selection_trunk(conditioned) if self.architecture == 'separate' else representation
        return self.content_head(representation).tanh(), self.selection_head(selection_representation).sigmoid()


def sparse_roundtrip(z, probability, threshold, scale, training, dense=False):
    if not torch.isfinite(z).all() or not torch.isfinite(probability).all() or z.detach().abs().max() > 1.000001:
        raise ValueError('Nonfinite or unbounded latent/probability')
    hard = torch.ones_like(probability) if dense else (probability >= threshold).to(probability)
    codes = torch.round((z.detach()+1)*127.5).clamp(0, 255).to(torch.uint8)
    message = pack_sparse(codes.cpu().numpy(), hard.detach().cpu().numpy().astype(bool), scale)
    delivered, mask = unpack_sparse(message, z.shape, scale)
    received_mask = torch.from_numpy(mask.copy()).to(z)
    received_z = (torch.from_numpy(delivered).to(z)/127.5-1)*received_mask
    if training:
        # Forward remains exactly unpacked bytes. STE provides content and mask gradients.
        quantized = codes.to(z.dtype)/127.5-1
        content_proxy = quantized+(z-z.detach())
        gate = hard if dense else hard+(probability-probability.detach())
        proxy = content_proxy*gate
        received_z = received_z+(proxy-proxy.detach())
        if not dense:
            received_mask = received_mask+(gate-gate.detach())
    return received_z, received_mask, message, dict(selected=int(mask.sum()), total=mask.size, serialized_bytes=len(message))


class JointCodec(SemanticIncrementCodec):
    def __init__(self, config, settings, architecture):
        # Bypass old selector-only freezing; all NEW communication modules train.
        PairCodec.__init__(self, config, 'conditional')
        self.settings = dict(settings)
        self.architecture = architecture
        self.encoders = nn.ModuleList(Sender(encoder, architecture, settings['initial_bias']) for encoder in self.encoders)
        self.selection_mode = 'learned'
        self.last_soft_rate = None
        self.last_masks = []

    def load_warm_start(self, state):
        if state['mode'] != 'conditional' or state['config'] != self.cfg:
            raise ValueError('Dense warm-start mismatch')
        weights = state['codec']
        for name in ('summaries', 'decoders'):
            getattr(self, name).load_state_dict({k[len(name)+1:]: v for k, v in weights.items() if k.startswith(name+'.')}, strict=True)
        for scale, sender in enumerate(self.encoders):
            prefix = f'encoders.{scale}.net.'
            trunk = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix) and k[len(prefix):].split('.')[0] in ('0', '2')}
            sender.trunk.load_state_dict(trunk, strict=True)
            sender.content_head.load_state_dict({k[len(prefix+'4.'):]: v for k, v in weights.items() if k.startswith(prefix+'4.')}, strict=True)
            if self.architecture == 'separate':
                sender.selection_trunk.load_state_dict(trunk, strict=True)

    def gradient_groups(self):
        groups = dict(summary=list(self.summaries.parameters()), decoder=list(self.decoders.parameters()),
                      content_head=[], selection_head=[], content_or_shared_trunk=[])
        if self.architecture == 'separate':
            groups['selection_trunk'] = []
        for sender in self.encoders:
            groups['content_head'] += list(sender.content_head.parameters())
            groups['selection_head'] += list(sender.selection_head.parameters())
            groups['content_or_shared_trunk'] += list(sender.trunk.parameters())
            if self.architecture == 'separate':
                groups['selection_trunk'] += list(sender.selection_trunk.parameters())
        return groups

    def sender_selected_messages(self, sender, received_summaries, ledger):
        if self.selection_mode not in ('learned', 'dense'):
            raise ValueError(self.selection_mode)
        restored, masks, counts, expected = [], [], [], []
        full_values = bitmap_bytes = 0
        for scale, (encoder, feature, summary) in enumerate(zip(self.encoders, sender, received_summaries)):
            z, probability = encoder(feature, summary)
            value, mask, message, count = sparse_roundtrip(z, probability, self.settings['threshold'], scale,
                                                         self.training, self.selection_mode == 'dense')
            ledger.add('feature', message)
            restored.append(value); masks.append(mask); counts.append(count)
            expected.append(probability.sum()*z.shape[1])
            full_values += z.numel()
            bitmap_bytes += math.ceil(probability.numel()/8)
        self.last_masks = masks
        fixed = sum(len(message) for kind, message in ledger.messages if kind != 'feature')+32*len(sender)
        # Fixed feedback length; the task objective trains its contents. Exact bytes are in ledger.
        self.last_soft_rate = (sum(expected)+fixed+bitmap_bytes)/(full_values+fixed)
        return restored, masks, counts


def task_gradient_audit(loss, rate, codec):
    groups = codec.gradient_groups()
    parameters = [p for group in groups.values() for p in group]
    task = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    rate_grad = torch.autograd.grad(rate, parameters, retain_graph=True, allow_unused=True)
    report, offset = {}, 0
    for name, params in groups.items():
        gs = task[offset:offset+len(params)]
        rs = rate_grad[offset:offset+len(params)]
        report[name] = dict(task_abs_sum=sum(float(g.abs().sum()) for g in gs if g is not None),
                            rate_abs_sum=sum(float(g.abs().sum()) for g in rs if g is not None),
                            finite=all(bool(torch.isfinite(g).all()) for g in (*gs, *rs) if g is not None))
        if not report[name]['finite'] or report[name]['task_abs_sum'] <= 0:
            raise AssertionError('Missing/nonfinite task gradient: '+name)
        offset += len(params)
    if report['selection_head']['rate_abs_sum'] <= 0:
        raise AssertionError('Selection head must receive rate gradient')
    return report
