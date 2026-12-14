"""Launch isolated demand-only smoke then full in the active server environment."""
import os
import subprocess
import sys
from stress_release import HERE,read,save,verify
from run import stamp,preflight

def main():
    verify();preflight();prior=HERE.parent/'joint_spatiotemporal_v1/runs/full_20261206_212103'
    for name in ('partial_results.json','suite_result.json','clean/frame_indices.json','clean/predictions.zip','ego/predictions.zip'):
        if not (prior/name).is_file():raise FileNotFoundError(prior/name)
    weak=HERE.parent/'demand_feedback_sensitivity_v1/runs/all_20261209_174207_239809/evaluate'
    for name in ('result.json','feedback_age1/predictions.zip'):
        if not (weak/name).is_file():raise FileNotFoundError(weak/name)
    (HERE/'runs').mkdir(exist_ok=True);tag='all_'+stamp();out=HERE/'runs'/tag;log=HERE/'runs'/(tag+'.log')
    with log.open('x') as stream:
        process=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--stage','all','--output-dir',str(out)],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    save(HERE/'runs'/('launch_'+tag+'.json'),dict(pid=process.pid,output=str(out),log=str(log)))
    print('DEMAND_STRESS_LAUNCHED PID:',process.pid);print('log:',log);print('result_when_complete:',out/'evaluate/result.json')
    print('10 modes x10 smoke frames, then10 modes x2090 common frames if smoke passes. Launch is not completion.')
    print('Progress: python '+str(HERE/'status.py'))
if __name__=='__main__':main()
