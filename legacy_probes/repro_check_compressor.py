"""Read-only CPU inspection of compressor checkpoint tensors."""
import argparse
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoints', nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(2)
    for filename in args.checkpoints:
        path = Path(filename)
        print(f'\nCHECKPOINT: {path}', flush=True)
        if not path.is_file():
            print('MISSING: skipped')
            continue
        state = torch.load(path, map_location='cpu', weights_only=True)
        for wrapper in ('state_dict', 'model_state_dict'):
            if isinstance(state, dict) and wrapper in state:
                state = state[wrapper]
                break
        found = 0
        for key, value in state.items():
            if 'naive_compressor_list.' not in key or '.encoder.' not in key:
                continue
            if not torch.is_tensor(value):
                continue
            found += 1
            t = value.detach().to(torch.float64)
            print(f'{key} shape={list(value.shape)} dtype={value.dtype}')
            print(f'  finite={bool(torch.isfinite(t).all())} '
                  f'nonzero={int(torch.count_nonzero(t))}/{t.numel()} '
                  f'min={t.min().item():.8e} max={t.max().item():.8e} '
                  f'abs_mean={t.abs().mean().item():.8e}')
        print(f'ENCODER_TENSORS_FOUND: {found}', flush=True)
        del state
    print('\nCPU_CHECK_DONE')


if __name__ == '__main__':
    main()
