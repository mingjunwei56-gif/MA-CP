"""smoke/evaluate/all; full follows only a successful smoke in all mode."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone,timedelta
import os
from pathlib import Path
import subprocess
import sys
from stress_release import HERE,read,save,verify
from stress_support import profiles

def stamp():return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
def preflight():
    if os.name!='posix':raise RuntimeError('Run real-data evaluation on the Linux cosdh server')
    fs=os.statvfs(HERE)
    if fs.f_files and fs.f_favail<180:raise RuntimeError('At least180 free inodes required; no cleanup performed')
@contextmanager
def lock():
    import fcntl
    (HERE/'runs').mkdir(exist_ok=True)
    with (HERE/'runs/.suite.lock').open('a+') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another demand stress suite is active')
        stream.seek(0);stream.truncate();stream.write(str(os.getpid()));stream.flush()
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=('plan','smoke','evaluate','all'),default='plan');parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--prior-run',type=Path,default=HERE.parent/'joint_spatiotemporal_v1/runs/full_20261206_212103')
    parser.add_argument('--weak-run',type=Path,default=HERE.parent/'demand_feedback_sensitivity_v1/runs/all_20261209_174207_239809');args=parser.parse_args();verify()
    if args.stage=='plan':
        settings=read(HERE/'settings.json');print('10 modes:',', '.join(settings['modes']))
        for name,row in profiles(settings).items():print(name,row)
        print('smoke10/common2090 frames; seed303; larger demand pose uncertainty ONLY; current features and boxes clean.');return
    preflight();out=(args.output_dir or HERE/'runs'/(args.stage+'_'+stamp())).resolve()
    env=dict(os.environ,PYTHONHASHSEED='0',MPLBACKEND='Agg',CUDA_VISIBLE_DEVICES='GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7')
    with lock():
        if out.exists():raise FileExistsError(out)
        out.mkdir(parents=True,exist_ok=False)
        for task in (('smoke','evaluate') if args.stage=='all' else (args.stage,)):
            print('Running:',task,'10 stress modes per frame',flush=True)
            command=[sys.executable,'-u',str(HERE/'evaluate_stress.py'),'--task',task,'--output-dir',str(out/task),'--prior-run',str(args.prior_run.resolve()),'--weak-run',str(args.weak_run.resolve())]
            # Stream only concise evaluator summaries; source dataset/model prints stay in this task log.
            with (out/(task+'.log')).open('x') as log:code=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            if code:raise RuntimeError(f'{task} failed; original and partial evidence retained: {out/(task+".log")}')
            result=read(out/task/'result.json')
            for name,row in result['results'].items():
                change=result['diagnosis']['groups'][name]['change_vs_native_pp'];mask=row['selection'];flip='N/A' if mask is None or mask['mask_flip_fraction'] is None else f"{100*mask['mask_flip_fraction']:.3f}%"
                print(f"{name}: frames={row['frames']} AP70={row['ap70']:.6f} change_pp={change:+.6f} mask_flip={flip}",flush=True)
            print(result['status'],'zero_bitwise:',result['verified_frames']['zero_identity'],'reference:',result['reference_status'],flush=True)
        save(out/'pipeline_result.json',dict(status='DEMAND_STRESS_PIPELINE_OK',stage=args.stage,result=str(out/('evaluate' if args.stage in ('evaluate','all') else 'smoke')/'result.json')))
        print('DEMAND_STRESS_PIPELINE_OK',out,flush=True)
if __name__=='__main__':main()
