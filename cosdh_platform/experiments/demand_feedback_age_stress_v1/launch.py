"""Launch isolated demand-only smoke then full in the active server environment."""
import os
import argparse
import subprocess
import sys
from age_release import HERE,read,save,verify
from run import stamp,preflight
from runtime_check import evaluation_env,run_preflight

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',help='Explicit CUDA_VISIBLE_DEVICES; default preserves inherited selection, otherwise the historical GPU UUID')
    parser.add_argument('--diagnose-only',action='store_true',help='Run environment diagnostics without launching smoke/full evaluation')
    args=parser.parse_args();verify();preflight();env=evaluation_env(args.gpu)
    (HERE/'runs').mkdir(exist_ok=True);diagnostic=HERE/'runs'/('cuda_preflight_'+stamp()+'.json')
    print('Checking Python:',sys.executable,'GPU visibility:',repr(env['CUDA_VISIBLE_DEVICES']),flush=True)
    run_preflight(env,diagnostic)
    if args.diagnose_only:print('CUDA diagnosis passed; no evaluation launched.',diagnostic);return
    prior=HERE.parent/'joint_spatiotemporal_v1/runs/full_20261206_212103'
    for name in ('partial_results.json','suite_result.json','clean/frame_indices.json','clean/predictions.zip','ego/predictions.zip'):
        if not (prior/name).is_file():raise FileNotFoundError(prior/name)
    stress=HERE.parent/'demand_feedback_stress_v1/runs/all_20261209_201754_406988/evaluate'
    for name in ('result.json','pose_t2_r5/predictions.zip','joint_t2_r5/predictions.zip'):
        if not (stress/name).is_file():raise FileNotFoundError(stress/name)
    (HERE/'runs').mkdir(exist_ok=True);tag='all_'+stamp();out=HERE/'runs'/tag;log=HERE/'runs'/(tag+'.log')
    with log.open('x') as stream:
        process=subprocess.Popen([sys.executable,'-u',str(HERE/'run.py'),'--stage','all','--output-dir',str(out)],env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    save(HERE/'runs'/('launch_'+tag+'.json'),dict(pid=process.pid,output=str(out),log=str(log),python=sys.executable,cuda_visible_devices=env['CUDA_VISIBLE_DEVICES'],preflight=str(diagnostic)))
    print('DEMAND_AGE_STRESS_LAUNCHED PID:',process.pid);print('log:',log);print('result_when_complete:',out/'evaluate/result.json')
    print('8 modes x10 smoke frames, then8 modes x2090 common frames if smoke passes. Launch is not completion.')
    print('Progress: python '+str(HERE/'status.py'))
if __name__=='__main__':main()
