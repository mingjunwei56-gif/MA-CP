"""Run the unchanged Phase1 trainer with exactly one epoch per method."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['plan', 'train', 'evaluate'], default='train')
    args, extra = parser.parse_known_args()
    if any(x == '--config' or x.startswith('--config=') for x in extra):
        parser.error('This entry point fixes --config to the one-epoch configuration.')
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError('One-epoch file hash mismatch: ' + name)
    base = json.loads((HERE.parent / 'config.json').read_text(encoding='utf-8'))
    config = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
    changed = {k for k in base.keys() | config.keys() if base.get(k) != config.get(k)}
    if changed != {'epochs'} or config['epochs'] != 1:
        raise ValueError('Only epochs may differ from the original configuration.')
    command = [sys.executable, str(HERE.parent / 'run.py'), '--task', args.task,
               '--config', str(HERE / 'config.json'), *extra]
    if args.task != 'plan' and not any(x == '--output-dir' or x.startswith('--output-dir=') for x in extra):
        output = HERE.parent / 'runs' / f'{args.task}_one_epoch_{datetime.now():%Y%m%d_%H%M%S}'
        command += ['--output-dir', str(output)]
        print('Output:', output, flush=True)
    print('Epochs per method: 1; methods: independent, decoder_side, conditional.', flush=True)
    if args.task == 'train':
        print('Fresh training for all three methods; existing runs are preserved. No batch resume.', flush=True)
    raise SystemExit(subprocess.call(command))


if __name__ == '__main__':
    main()
