"""Launch isolated demand-only smoke then full in the active server environment."""
import os
import subprocess
import sys
from feedback_release import HERE,read,save,verify
from run import stamp,preflight

def main():
    verify();preflight();prior=HERE.parent/'joint_spatiotemporal_v1/runs/full_20261206_212103'
    for name in ('partial_results.json','suite_result.json','clean/frame_indices.json','clean/predictions.zip','ego/predictions.zip'):
        if not (prior/name).is_file():raise FileNotFoundError(prior/name)
    (HERE/'runs').mkdir(exist_ok=True);tag='all_'+stamp();out=HERE/'runs'/tag;log=HERE/'runs'/(tag+'.log')
    with log.open('x') as stream:
        process=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--stage','all','--output-dir',str(out)],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    save(HERE/'runs'/('launch_'+tag+'.json'),dict(pid=process.pid,output=str(out),log=str(log)))
    print('DEMAND_FEEDBACK_LAUNCHED PID:',process.pid);print('log:',log);print('result_when_complete:',out/'evaluate/result.json')
    print('6 modes x10 smoke frames, then6 modes x2090 common frames if smoke passes. Launch is not completion.')
    print('Progress: python '+str(HERE/'status.py'))
if __name__=='__main__':main()
