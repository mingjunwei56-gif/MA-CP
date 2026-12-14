"""Restore the original standalone validation initialization and retain failures."""
import hashlib
import json
import random

import numpy as np
import torch


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state().clone(),
                cuda=[s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def rng_fingerprint(state):
    digest = hashlib.sha256(repr(state['python']).encode())
    kind, keys, offset, cached, gauss = state['numpy']
    digest.update(kind.encode())
    digest.update(keys.tobytes())
    digest.update(repr((offset, cached, gauss)).encode())
    digest.update(state['torch'].numpy().tobytes())
    for tensor in state['cuda']:
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


def tensor_mapping_hash(mapping):
    digest = hashlib.sha256()
    for key, value in sorted(mapping.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def prepare_reference_validation(phase1, args, config, dense_state, codec_class, perception):
    # This matches run.py:evaluate for the conditional mode. In particular, do
    # not reuse a validation dataset/RNG stream consumed by the training loop.
    phase1.seed(config['seed'])
    _, reference_base, fresh_dataset, _ = phase1.build(args, config, train=False, split='validate')
    original = codec_class(config, 'conditional').to(config['device']).eval()
    original.load_state_dict(dense_state['codec'], strict=True)
    state = capture_rng()
    expected = reference_base.state_dict()
    actual = perception.state_dict()
    if expected.keys() != actual.keys() or any(not torch.equal(expected[k].cpu(), actual[k].detach().cpu()) for k in expected):
        raise AssertionError('Frozen perception state differs from fresh original checkpoint')
    del reference_base
    return fresh_dataset, original, state


def persist_reference_check(out, comparison, reference, frames_limited=False):
    current = comparison['dense_conditional']
    differences = {k: current[k] - reference[k] for k in ('ap30', 'ap50', 'ap70')} if reference else {}
    checks = dict(status='SKIPPED_PARTIAL' if frames_limited else 'NOT_PROVIDED',
                  tolerance=1e-7, ap_difference=differences,
                  current=current, reference=reference)
    if reference and not frames_limited:
        samples_match = current['frames'] == reference['frames'] and current['gt_sha256'] == reference['gt_sha256']
        checks['status'] = 'MATCHED' if samples_match and all(abs(v) <= checks['tolerance'] for v in differences.values()) else 'FAILED'
        checks['samples_and_gt_match'] = samples_match
    (out/'comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    (out/'reference_check.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    return checks
