"""Inference-only ablation: zero fused scale 2 before BEV decoding.

Leaves non-ego late-fusion predictions, weights, and source model unchanged.
Reuses the official inference entry point and AP evaluation.
"""
import argparse
import runpy
import sys
import torch
from opencood.tools import train_utils


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--epoch', required=True, type=int)
    opt = p.parse_args()
    original_create = train_utils.create_model
    counter = {'calls': 0}
    handles = []

    def create_with_ablation(cfg):
        model = original_create(cfg)
        assert len(model.fusion_net) == 3

        def zero_fused_scale(module, inputs, output):
            features, rate = output
            counter['calls'] += 1
            return torch.zeros_like(features), rate

        handles.append(model.fusion_net[2].register_forward_hook(zero_fused_scale))
        print('ABLATION: fused scale 2 -> zero before BEV decoding; late branch unchanged.', flush=True)
        return model

    train_utils.create_model = create_with_ablation
    sys.argv = ['opencood.tools.inference', '--model_dir', opt.model_dir,
                '--epoch', str(opt.epoch), '--fusion_method', 'intermediatelate',
                '--save_vis_interval', '1000000', '--note', '_ablate_fused_scale2']
    try:
        runpy.run_module('opencood.tools.inference', run_name='__main__')
        assert counter['calls'] > 0, 'Ablation hook was never called'
        print('ABLATION_OK: zeroed fused scale 2 calls =', counter['calls'], flush=True)
    finally:
        train_utils.create_model = original_create
        for handle in handles:
            handle.remove()


if __name__ == '__main__':
    main()
