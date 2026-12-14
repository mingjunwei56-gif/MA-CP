"""Independent short training diagnostic; writes metrics, never checkpoints."""
import argparse
import csv
import hashlib
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils
from opencood.data_utils.datasets import build_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--pretrain_dir', required=True)
    p.add_argument('--pretrain_epoch', type=int, default=10)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=303)
    p.add_argument('--weight_decay', type=float, default=None,
                   help='Diagnostic override only; does not edit YAML.')
    p.add_argument('--output', default='repro_logs/30_short_train_seed303.csv')
    opt = p.parse_args()
    assert opt.steps > 0 and torch.cuda.is_available()
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed_all(opt.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = load_yaml(opt.config)
    if opt.weight_decay is not None:
        assert opt.weight_decay >= 0
        cfg['optimizer'].setdefault('args', {})['weight_decay'] = opt.weight_decay
    # Match the official entry point's dataset-before-model initialization order.
    dataset = build_dataset(cfg, visualize=False, train=True)
    model = train_utils.create_model(cfg)
    pre_cfg = load_yaml(str(Path(opt.pretrain_dir) / 'config.yaml'))
    pre = train_utils.create_model(pre_cfg)
    _, pre = train_utils.load_saved_model(opt.pretrain_dir, pre, epoch=opt.pretrain_epoch)
    names = ['pillar_vfe', 'scatter', 'backbone', 'cls_head', 'reg_head']
    if 'shrink_header' in cfg['model']['args']:
        names.append('shrink_conv')
    if 'dir_args' in cfg['model']['args']:
        names.append('dir_head')
    for name in names:
        getattr(model, name).load_state_dict(getattr(pre, name).state_dict(), strict=True)
    del pre
    model.cuda().train()
    criterion = train_utils.create_loss(cfg)
    optimizer = train_utils.setup_optimizer(cfg, model)
    loader = DataLoader(dataset, batch_size=cfg['train_params']['batch_size'],
                        num_workers=0, shuffle=True, drop_last=True,
                        collate_fn=dataset.collate_batch_train)
    activation = {}
    trace = {}

    def fingerprint(batch):
        digest = hashlib.sha256()
        def visit(value):
            if torch.is_tensor(value):
                arr = value.detach().cpu().contiguous().numpy()
                digest.update(str((arr.shape, arr.dtype)).encode())
                digest.update(arr.tobytes())
            elif isinstance(value, dict):
                for key in sorted(value, key=str):
                    digest.update(str(key).encode())
                    visit(value[key])
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)
            elif isinstance(value, np.ndarray):
                digest.update(str((value.shape, value.dtype)).encode())
                digest.update(value.tobytes())
            else:
                digest.update(repr(value).encode())
        visit(batch['ego'])
        return digest.hexdigest()

    def make_trace_hook(scale, stage):
        def hook(module, inputs, output):
            d = trace.setdefault(scale, {})
            if stage == 'encoder':
                x = inputs[0].detach()
                d['input_abs_mean'] = x.abs().mean().item()
                d['input_nonzero_fraction'] = torch.count_nonzero(x).item()/x.numel()
            if stage == 'bn':
                d['before_relu_positive_fraction'] = (output.detach() > 0).float().mean().item()
            key = stage + '_output_grad_abs_mean'
            d[key] = None
            def grad_hook(gradient):
                d[key] = gradient.detach().abs().mean().item()
            if output.requires_grad:
                output.register_hook(grad_hook)
        return hook

    def make_hook(scale):
        def hook(module, inputs, output):
            t = output.detach()
            activation[scale] = dict(activation_abs_mean=t.abs().mean().item(),
                                     activation_nonzero_fraction=torch.count_nonzero(t).item()/t.numel(),
                                     activation_max=t.abs().max().item())
        return hook

    handles = [c.encoder.register_forward_hook(make_hook(i))
               for i, c in enumerate(model.naive_compressor_list)]
    for i, c in enumerate(model.naive_compressor_list):
        for stage, module in [('encoder', c.encoder), ('bn', c.encoder[1]), ('decoder', c.decoder)]:
            handles.append(module.register_forward_hook(make_trace_hook(i, stage)))
    path = Path(opt.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['step', 'seed', 'scale', 'loss', 'weight_abs_mean_before_update',
              'grad_is_none', 'grad_abs_mean', 'grad_nonzero_fraction',
              'bn_gamma_abs_mean', 'activation_abs_mean',
              'activation_nonzero_fraction', 'activation_max', 'batch_sha256',
              'input_abs_mean', 'input_nonzero_fraction', 'before_relu_positive_fraction',
              'encoder_output_grad_abs_mean', 'bn_output_grad_abs_mean', 'decoder_output_grad_abs_mean']
    print('Independent FP32 training, no checkpoint writes. Seed:', opt.seed, flush=True)
    print('Weight decay:', cfg['optimizer']['args'].get('weight_decay', 0), flush=True)
    print('Batch size:', cfg['train_params']['batch_size'], 'Steps:', opt.steps, flush=True)
    done = 0
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for batch in loader:
            if batch is None or batch['ego']['object_bbx_mask'].sum() == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            batch_hash = fingerprint(batch)
            trace.clear()
            batch = train_utils.to_device(batch, torch.device('cuda'))
            batch['ego']['epoch'] = 0
            prediction = model(batch['ego'])
            loss = criterion(prediction, batch['ego']['label_dict'])
            assert bool(torch.isfinite(loss)), 'Nonfinite loss'
            loss.backward()
            for i, compressor in enumerate(model.naive_compressor_list):
                weight = compressor.encoder[0].weight
                grad = weight.grad
                if grad is not None:
                    assert bool(torch.isfinite(grad).all()), 'Nonfinite encoder gradient'
                row = dict(step=done, seed=opt.seed, scale=i, loss=loss.item(),
                           weight_abs_mean_before_update=weight.detach().abs().mean().item(),
                           grad_is_none=grad is None,
                           grad_abs_mean=None if grad is None else grad.abs().mean().item(),
                           grad_nonzero_fraction=None if grad is None else torch.count_nonzero(grad).item()/grad.numel(),
                           bn_gamma_abs_mean=compressor.encoder[1].weight.detach().abs().mean().item(),
                           batch_sha256=batch_hash, **activation[i], **trace[i])
                writer.writerow(row)
                if done % 10 == 0:
                    print(row, flush=True)
            optimizer.step()
            file.flush()
            done += 1
            del prediction, loss, batch
            if done >= opt.steps:
                break
    for handle in handles:
        handle.remove()
    assert done == opt.steps, f'Only {done} valid steps'
    print('SHORT_TRAIN_OK:', path, 'No checkpoints saved.', flush=True)


if __name__ == '__main__':
    main()
