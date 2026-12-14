"""Start smoke->full in background; never imply evaluation has completed."""
import os
import subprocess
import sys
from pathlib import Path
from run import stamp,preflight
from se3_release import HERE,save,verify


def main():
    if os.name!='posix':raise RuntimeError('Run on Linux server in cosdh environment')
    verify();preflight('all');(HERE/'runs').mkdir(exist_ok=True)
    tag='all_'+stamp();out=HERE/'runs'/tag;log=HERE/'runs'/(tag+'.log')
    with log.open('x') as stream:
        process=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--stage','all','--output-dir',str(out)],
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    save(HERE/'runs'/('launch_'+tag+'.json'),dict(pid=process.pid,log=str(log),output=str(out)))
    print('SIXDOF_SMOKE_THEN_FULL_LAUNCHED PID:',process.pid)
    print('log:',log);print('full_result_when_complete:',out/'full/suite_result.json')
    print('11 smoke cases, then 28 full cases x2090 frames only after smoke passes. Launch is not completion.')
    print('Progress: python '+str(HERE/'status.py'))


if __name__=='__main__':main()
