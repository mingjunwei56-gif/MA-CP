"""Read-only checkpoint diagnostic: backward only, no optimizer or saving."""
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils
from opencood.data_utils.datasets import build_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir', required=True)
    p.add_argument('--epoch', type=int, default=1)
    p.add_argument('--batches', type=int, default=3)
    opt = p.parse_args()
    assert opt.batches > 0
    random.seed(303)
    np.random.seed(303)
    torch.manual_seed(303)
    torch.cuda.manual_seed_all(303)
    assert torch.cuda.is_available()
    cfg = load_yaml(None, opt)
    model = train_utils.create_model(cfg)
    epoch, model = train_utils.load_saved_model(opt.model_dir, model, epoch=opt.epoch)
    model.cuda().train()
    criterion = train_utils.create_loss(cfg)
    dataset = build_dataset(cfg, visualize=False, train=True)
    loader = DataLoader(dataset, batch_size=cfg['train_params']['batch_size'],
                        num_workers=0, shuffle=True, drop_last=True,
                        collate_fn=dataset.collate_batch_train)
    print('Checkpoint epoch:', epoch, 'Batch size:', cfg['train_params']['batch_size'], flush=True)
    done = 0
    for batch in loader:
        if batch is None or batch['ego']['object_bbx_mask'].sum() == 0:
            continue
        model.zero_grad(set_to_none=True)
        batch = train_utils.to_device(batch, torch.device('cuda'))
        batch['ego']['epoch'] = max(epoch - 1, 0)
        prediction = model(batch['ego'])
        loss = criterion(prediction, batch['ego']['label_dict'])
        assert bool(torch.isfinite(loss)), 'Nonfinite loss'
        loss.backward()
        print(f'BATCH {done} loss={loss.item():.8f}', flush=True)
        for i, compressor in enumerate(model.naive_compressor_list):
            for name, param in compressor.encoder.named_parameters():
                grad = param.grad
                if grad is None:
                    summary = 'grad=None'
                else:
                    g = grad.detach().double()
                    decay = param.detach().double() * cfg['optimizer']['args'].get('weight_decay', 0)
                    summary = (f'grad_nonzero={int(torch.count_nonzero(g))}/{g.numel()} '
                               f'grad_abs_mean={g.abs().mean().item():.8e} '
                               f'grad_abs_max={g.abs().max().item():.8e} '
                               f'finite={bool(torch.isfinite(g).all())} '
                               f'weight_decay_term_abs_mean={decay.abs().mean().item():.8e}')
                print(f'  scale={i} encoder.{name} requires_grad={param.requires_grad} {summary}', flush=True)
        done += 1
        del prediction, loss, batch
        if done >= opt.batches:
            break
    assert done == opt.batches, f'Only {done} valid batches'
    print('GRAD_PROBE_OK: no optimizer steps; no checkpoints saved.', flush=True)


if __name__ == '__main__':
    main()
