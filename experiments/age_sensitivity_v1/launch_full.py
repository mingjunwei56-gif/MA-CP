"""Launch the fixed full scan on Linux without tying it to the SSH session."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from run import verify_release

if __name__=='__main__':
    verify_release()
    if os.name!='posix':raise SystemExit('Run on the Linux server in the cosdh environment.')
    here=Path(__file__).resolve().parent
    fs=os.statvfs(here)
    if fs.f_files and fs.f_favail<600:raise SystemExit(f'Only {fs.f_favail} free inodes. Full scan not started.')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    runs=here/'runs';runs.mkdir(exist_ok=True)
    out=runs/f'full_{stamp}';log=runs/f'full_{stamp}.log'
    with log.open('x') as stream:
        process=subprocess.Popen([sys.executable,'-u',str(here/'run.py'),'--stage','full','--output-dir',str(out)],
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    print('FULL_SCAN_LAUNCHED PID:',process.pid)
    print('log:',log)
    print('result_when_complete:',out/'suite_result.json')
    print('Expected: 7 cases, same eligible frames after excluding first5 per scene. Launch does not imply completion.')
