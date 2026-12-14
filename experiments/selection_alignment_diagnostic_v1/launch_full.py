"""Launch fixed six-mode diagnosis on Linux in the current conda environment."""
from datetime import datetime, timezone, timedelta
import os
import subprocess
import sys

from diagnostic_release import HERE, PARENT, verify


def main():
    verify()
    if os.name != 'posix':
        raise RuntimeError('Run this launcher on the Linux server in the cosdh environment')
    source = PARENT/'runs/full_20261206_212103'
    for relative in ('partial_results.json', 'age1_xy0.2_yaw0.5/predictions.zip', 'age1_xy0_yaw0/predictions.zip'):
        if not (source/relative).is_file():
            raise FileNotFoundError(source/relative)
    fs = os.statvfs(HERE)
    if fs.f_files and fs.f_favail < 100:
        raise RuntimeError('At least100 free inodes required; no job launched')
    runs = HERE/'runs'
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    output, log = runs/f'evaluate_{stamp}', runs/f'evaluate_{stamp}.log'
    with log.open('x') as stream:
        process = subprocess.Popen([sys.executable, '-u', str(HERE/'run_diagnostic.py'), '--task', 'evaluate', '--output-dir', str(output)],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    print('SELECTION_ALIGNMENT_FULL_LAUNCHED PID:', process.pid)
    print('log:', log)
    print('result_when_complete:', output/'result.json')
    print('Expected2090 common frames,6 modes,fixed age1/seed303,no training. Launch does not imply completion.')


if __name__ == '__main__':
    main()
