"""Observe selection masks; estimate feature payload, not physical traffic."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils, inference_utils
from opencood.data_utils.datasets import build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--epoch', type=int, default=26)
    parser.add_argument('--frames', type=int, default=10)
    parser.add_argument('--output', default='repro_logs/22_comm_probe.json')
    opt = parser.parse_args()
    assert opt.frames > 0
    cfg = load_yaml(None, opt)
    cfg['validate_dir'] = cfg['test_dir']
    cfg['fusion']['core_method'] = 'intermediatelate'
    model = train_utils.create_model(cfg)
    epoch, model = train_utils.load_saved_model(opt.model_dir, model, epoch=opt.epoch)
    assert torch.cuda.is_available(), 'CUDA required for this probe'
    model.cuda().eval()
    random.seed(303)
    np.random.seed(303)
    torch.manual_seed(303)
    torch.cuda.manual_seed_all(303)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    assert model.compression and not any(m.fully for m in model.fusion_net)
    current = []
    encoded = {}
    pre_relu = {}
    context = {'ego': True}
    handles = []

    def model_pre_hook(module, inputs):
        context['ego'] = bool(inputs[0].get('_ego_flag', True))

    handles.append(model.register_forward_pre_hook(model_pre_hook))

    def tensor_stats(tensor):
        if tensor.numel() == 0:
            return dict(count=0, nonzero=0, finite=True, minimum=None, maximum=None)
        return dict(count=tensor.numel(), nonzero=int(torch.count_nonzero(tensor).item()),
                    finite=bool(torch.isfinite(tensor).all().item()),
                    minimum=float(tensor.min().item()), maximum=float(tensor.max().item()))

    def make_bn_hook(scale):
        def hook(module, inputs, output):
            if context['ego']:
                pre_relu[scale] = tensor_stats(output[1:])
        return hook

    def make_encoder_hook(scale):
        def hook(module, inputs, output):
            if not context['ego']:
                return
            # Diagnostic on the full sender-grid latent tensor, BEFORE selection.
            remote = output[1:].to(torch.float16)
            nonzero = int(torch.count_nonzero(remote).item())
            count = remote.numel()
            encoded[scale] = dict(
                remote_latent_shape=list(remote.shape),
                unselected_fp16_nonzero_values=nonzero,
                unselected_total_values=count,
                unselected_nonzero_fraction=nonzero / count if count else 0.0,
                fp32_after_relu=tensor_stats(output[1:]),
                fp32_before_relu=pre_relu[scale])
        return hook

    def make_hook(scale, channels):
        def hook(module, inputs, output):
            masks, rate = output
            # Batch size is one: first agent is ego, excluded from payload.
            assert int(inputs[1]) == 1
            remote = masks[1:]
            selected = int(torch.count_nonzero(remote).item())
            possible = remote.numel()
            current.append(dict(scale=scale, mask_hw=list(masks.shape[-2:]),
                                collaborators=int(remote.shape[0]),
                                selected_positions=selected,
                                possible_positions=possible,
                                selected_fraction=selected / possible if possible else 0.0,
                                compressed_channels=channels,
                                encoder_diagnostic=encoded[scale],
                                feature_payload_bytes_fp16_estimate=selected * channels * 2))
        return hook

    for i, fusion in enumerate(model.fusion_net):
        channels = model.naive_compressor_list[i].encoder[0].out_channels
        handles.append(model.naive_compressor_list[i].encoder[1].register_forward_hook(make_bn_hook(i)))
        handles.append(model.naive_compressor_list[i].encoder.register_forward_hook(make_encoder_hook(i)))
        handles.append(fusion.naive_communication.register_forward_hook(make_hook(i, channels)))
    dataset = build_dataset(cfg, visualize=True, train=False)
    loader = DataLoader(Subset(dataset, range(min(opt.frames, len(dataset)))),
                        batch_size=1, num_workers=0, shuffle=False,
                        collate_fn=dataset.collate_batch_test)
    rows = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if batch is None:
                continue
            current.clear()
            encoded.clear()
            pre_relu.clear()
            batch = train_utils.to_device(batch, torch.device('cuda'))
            inference_utils.inference_late_fusion(batch, model, dataset)
            assert len(current) == len(model.fusion_net), current
            payload = sum(x['feature_payload_bytes_fp16_estimate'] for x in current)
            rows.append(dict(frame=index, scales=list(current),
                             feature_payload_bytes_fp16_estimate=payload))
            print(f'frame={index} scales={len(current)} feature_estimate={payload / 1024:.2f} KiB', flush=True)
            for scale in current:
                diag = scale['encoder_diagnostic']
                print(f"  scale={scale['scale']} latent_nonzero_before_selection={diag['unselected_nonzero_fraction']:.4%}", flush=True)
                print('    FP32 before ReLU:', diag['fp32_before_relu'], flush=True)
                print('    FP32 after ReLU:', diag['fp32_after_relu'], flush=True)
    for handle in handles:
        handle.remove()
    assert rows, 'No valid frames'
    result = dict(epoch=epoch, completed_frames=len(rows),
                  scope='Receiver-grid selected feature payload estimate at 2 bytes/value; excludes detection boxes, masks/indices, requests, poses, headers, retransmissions. No physical channel measurement.',
                  encoder_diagnostic_scope='Full remote sender-grid latent values after FP16 casting, BEFORE selection. Not combined with receiver-grid masks; not sparse transmitted payload.',
                  mean_feature_payload_bytes_fp16_estimate=sum(r['feature_payload_bytes_fp16_estimate'] for r in rows) / len(rows),
                  frames=rows)
    path = Path(opt.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Mean feature payload estimate KiB:', result['mean_feature_payload_bytes_fp16_estimate'] / 1024)
    print('COMM_PROBE_OK:', path)


if __name__ == '__main__':
    main()
