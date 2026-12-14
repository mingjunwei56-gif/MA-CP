"""Launch the ten-case full suite on Linux independently of the SSH session."""
from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import subprocess
import sys

from release import HERE, verify, check_baseline


def main():
    verify()
    if os.name != 'posix':
        raise RuntimeError('Run on Linux server in the cosdh environment')
    check_baseline(HERE.parents[2]/'CoSDH-main/opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18')
    fs = os.statvfs(HERE)
    if fs.f_files and fs.f_favail < 250:
        raise RuntimeError('Insufficient free inodes; suite not launched')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    runs = HERE/'runs'
    runs.mkdir(exist_ok=True)
    out, log = runs/f'full_{stamp}', runs/f'full_{stamp}.log'
    with log.open('x') as stream:
        process = subprocess.Popen([sys.executable, '-u', str(HERE/'run.py'), '--stage', 'full', '--output-dir', str(out)],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    print('JOINT_FULL_SCAN_LAUNCHED PID:', process.pid)
    print('log:', log)
    print('result_when_complete:', out/'suite_result.json')
    print('Expected:10 cases,2090 common frames each,one seed303. Launch does not imply completion.')


if __name__ == '__main__':
    main()
