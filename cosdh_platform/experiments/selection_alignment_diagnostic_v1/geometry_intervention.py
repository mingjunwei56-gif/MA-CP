"""Route the ORIGINAL Where2comm warp calls; do not reimplement selection/fusion."""
from contextlib import contextmanager
from types import MethodType

import numpy as np
import torch

MODES = {
    'native_reference': (False, False, False),
    'identity': (False, False, True),
    'selection_oracle': (True, False, True),
    'alignment_oracle': (False, True, True),
    'both_oracle': (True, True, True),
    'clean_pose_reference': (True, True, False),
}


def variant_batch(batch, snapshot, clean_late=False, clean_pair=False):
    output = {key: dict(content) for key, content in batch.items()}
    if set(output) != set(snapshot):
        raise ValueError('Snapshot agent set differs')
    for key, content in output.items():
        original = snapshot[key]
        if list(content['cav_id_list']) != original['cav_id_list']:
            raise ValueError('Snapshot agent order differs')
        if clean_late:
            content['transformation_matrix'] = torch.from_numpy(np.array(original['transformation_matrix'], copy=True)).to(content['transformation_matrix'])
        if clean_pair:
            content['pairwise_t_matrix'] = torch.from_numpy(np.array(original['pairwise_t_matrix'], copy=True)).unsqueeze(0).to(content['pairwise_t_matrix'])
    return output


def compare_masks(baseline, candidate):
    if set(baseline) != set(candidate):
        raise AssertionError('Captured scales differ')
    out = {}
    for scale, first in baseline.items():
        second = candidate[scale]
        if first.shape != second.shape:
            raise AssertionError('Mask shape differs')
        a, b = first[1:] > 0, second[1:] > 0
        intersection, union = int((a & b).sum()), int((a | b).sum())
        out[str(scale)] = dict(remote_cells=a.numel(), selected=int(b.sum()),
            baseline_selected=int(a.sum()), flipped=int((a != b).sum()), intersection=intersection, union=union)
    return out


class GeometryIntervention:
    """Single-batch/single-thread diagnostic around a pinned original forward.

    Where2comm calls warp in this order for B=1: valid-area mask, confidence,
    compressed features. The wrapper verifies the order/count and restores the
    original global warp function even on errors. All actual tensor operations,
    communication thresholding and max fusion remain in the original code.
    """
    def __init__(self, model, normalize):
        self.model = model
        self.normalize = normalize
        self.active = False
        if model.training or len(model.fusion_net) != 3:
            raise ValueError('Pinned evaluation model with3 scales required')
        for module in model.fusion_net:
            if module.fully or module.fuse_modules.__class__.__name__ != 'MaxFusion':
                raise ValueError('Original sparse max-fusion configuration required')
        self.grid = (int(model.scatter.ny), int(model.scatter.nx))

    @contextmanager
    def mode(self, name, batch, snapshot):
        if self.active or name not in MODES:
            raise RuntimeError('Non-reentrant declared mode required')
        selection_clean, alignment_clean, wrap = MODES[name]
        is_direct_clean = name == 'clean_pose_reference'
        variant = variant_batch(batch, snapshot, clean_late=alignment_clean,
                                clean_pair=is_direct_clean)
        ego = batch['ego']
        record_len = ego['record_len']
        if record_len.numel() != 1 or ego['pairwise_t_matrix'].shape[0] != 1:
            raise ValueError('Batch size1 required')
        n = int(record_len[0])
        oracle_pair = torch.from_numpy(np.array(snapshot['ego']['pairwise_t_matrix'], copy=True)).unsqueeze(0).to(ego['pairwise_t_matrix'])
        noisy = self.normalize(ego['pairwise_t_matrix'].clone(), *self.grid, self.model.voxel_size[0])
        clean = self.normalize(oracle_pair.clone(), *self.grid, self.model.voxel_size[0])
        self.masks, self.warp_audit, self.feature_inputs = {}, [], {}
        self.active = True
        hooks, originals = [], []

        def capture(scale):
            def callback(module, inputs, output):
                if scale in self.masks:
                    raise AssertionError('Communication called twice for a scale')
                mask = output[0]
                if mask.ndim != 4 or mask.shape[0] != n or mask.shape[1] != 1:
                    raise AssertionError('Unexpected communication mask shape')
                self.masks[scale] = mask.detach().clone()
            return callback

        def capture_inputs(scale):
            def callback(module, inputs):
                if scale in self.feature_inputs:
                    raise AssertionError('Fusion called twice for a scale')
                self.feature_inputs[scale] = inputs[0].detach().clone()
            return callback

        def wrap_forward(original, scale):
            def forward(module, x, psm_single, lengths, affine, req_mask=None):
                if not torch.equal(lengths, record_len) or not torch.equal(affine, noisy):
                    raise AssertionError('Unexpected forward affine/agent ordering')
                namespace = original.__func__.__globals__
                warp = namespace['warp_affine_simple']
                calls = []

                def routed(src, matrix, size, *args, **kwargs):
                    ordinal = len(calls)
                    if ordinal >= 3:
                        raise AssertionError('Original warp call count changed')
                    role = ('validity', 'confidence', 'feature')[ordinal]
                    if not torch.equal(matrix, noisy[0, 0, :n]):
                        raise AssertionError('Original warp matrix changed')
                    if ordinal == 0 and (src.shape[1] != 1 or not torch.all(src == 1)):
                        raise AssertionError('First warp must be original valid-area ones')
                    if ordinal == 1 and (src.shape != psm_single.shape or not torch.equal(src, psm_single)):
                        raise AssertionError('Second warp must be confidence logits')
                    if ordinal == 2 and (src.shape != x.shape or not torch.equal(src, x)):
                        raise AssertionError('Third warp must be compressed feature tensor')
                    use_clean = selection_clean if ordinal < 2 else alignment_clean
                    chosen = clean[0, 0, :n] if use_clean else matrix
                    calls.append(dict(scale=scale, role=role, clean_historical_pose=use_clean))
                    return warp(src, chosen, size, *args, **kwargs)

                namespace['warp_affine_simple'] = routed
                try:
                    output = original(x, psm_single, lengths, affine, req_mask)
                    if len(calls) != 3:
                        raise AssertionError('Expected exactly3 original warp calls per scale')
                    self.warp_audit.extend(calls)
                    return output
                finally:
                    namespace['warp_affine_simple'] = warp
            return forward

        def check_scatter(module, inputs, output):
            if tuple(output['spatial_features'].shape[-2:]) != self.grid:
                raise AssertionError('Actual scatter grid differs from normalization grid')

        try:
            hooks.append(self.model.scatter.register_forward_hook(check_scatter))
            for scale, module in enumerate(self.model.fusion_net):
                hooks.append(module.register_forward_pre_hook(capture_inputs(scale)))
                hooks.append(module.naive_communication.register_forward_hook(capture(scale)))
                if wrap:
                    # Restore the original attribute ownership, not a permanent
                    # instance forward shadow on a class-defined method.
                    originals.append((module, module.__dict__.get('forward'), 'forward' in module.__dict__))
                    module.forward = MethodType(wrap_forward(module.forward, scale), module)
            yield variant
            if set(self.masks) != {0, 1, 2}:
                raise AssertionError('Missing original communication mask observations')
            if wrap and len(self.warp_audit) != 9:
                raise AssertionError('Expected9 routed original warps')
        finally:
            for module, old, owned in originals:
                if owned:
                    module.forward = old
                else:
                    del module.forward
            for hook in hooks:
                hook.remove()
            self.active = False
