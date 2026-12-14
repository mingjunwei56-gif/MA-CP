"""Isolated fixed-CoSDH six-DOF baseline. all = smoke, then full if smoke passes."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone,timedelta
import os
from pathlib import Path
import subprocess
import sys
from analysis import validate,prior_check,summarize
from plan import stage_plan
from se3_release import HERE,read,save,verify,check_baseline,sha


@contextmanager
def suite_lock():
    if os.name!='posix':yield;return
    import fcntl
    (HERE/'runs').mkdir(exist_ok=True)
    with (HERE/'runs/.suite.lock').open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another six-DOF suite is running')
        f.seek(0);f.truncate();f.write(str(os.getpid()));f.flush()
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def stamp():return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')


def preflight(stage):
    if os.name!='posix':raise RuntimeError('GPU evaluation runs on the Linux server; local checks use unittest/--plan-only')
    fs=os.statvfs(HERE);minimum=800 if stage in ('full','all') else 150
    if fs.f_files and fs.f_favail<minimum:raise RuntimeError(f'At least {minimum} free inodes required; no cleanup performed')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; activate cosdh environment')


def run_suite(stage,out,upstream,model,prior):
    settings=read(HERE/'settings.json');plan=stage_plan(settings,stage);count=settings['smoke_frames'] if stage=='smoke' else settings['expected_full_frames']
    manifest=verify();baseline=check_baseline(model)
    # Reuse only the immutable archive verifier; original experiment files are not edited.
    from pose6_dataset import reference
    archives=reference('_sixdof_predictions','age_sensitivity_v1','prediction_archive.py')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7',PYTHONHASHSEED='0',MPLBACKEND='Agg')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'plan.json',dict(stage=stage,settings=settings,cases=plan,baseline=baseline,release_sha256=manifest,prior_joint_summary=str(prior)))
    results={}
    for case in plan:
        name=case['name'];print('Running:',name,flush=True)
        command=[sys.executable,'-u',str(HERE/'evaluate.py'),'--upstream-root',str(upstream),'--model-dir',str(model),'--case',name,'--frames',str(count if stage=='smoke' else 0),'--output-dir',str(out/name)]
        with (out/(name+'.log')).open('x') as log:status=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if status:raise RuntimeError(f'{name} failed; evidence retained: {out/(name+".log")}')
        row=read(out/name/'result.json');results[name]=row;save(out/'partial_results.json',results)
        if name=='zero6':archives.verify_archives(out/'clean/predictions.zip',out/'zero6/predictions.zip',count)
        if name=='planar_compat':archives.verify_archives(out/'legacy_planar/predictions.zip',out/'planar_compat/predictions.zip',count)
        print(f"PASS {name}: frames={row['completed_frames']} AP50={row['ap50']:.6f} AP70={row['ap70']:.6f}",flush=True)
    checks=validate(results,plan,count)
    for a,b in (('clean','zero6'),('legacy_planar','planar_compat')):archives.verify_archives(out/a/'predictions.zip',out/b/'predictions.zip',count)
    prior_result=prior_check(results,prior,read) if stage=='full' else dict(status='SKIPPED_SMOKE')
    cases=summarize(results);status='SIXDOF_REFERENCE_FAILED' if prior_result['status']=='FAILED' else 'SIXDOF_'+stage.upper()+'_OK'
    summary=dict(status=status,completed_cases=len(results),completed_frames_per_case=count,epoch=26,seed=settings['seed'],
        gt_sha256=results['clean']['gt_sha256'],frame_indices_sha256=results['clean']['frame_indices_sha256'],zero_bitwise_frames=count,planar_compat_bitwise_frames=count,
        invariants=checks,prior_joint_reference=prior_result,prior_summary_sha256=sha(prior) if prior.is_file() else None,cases=cases,scope=settings['scope'],time_basis=settings['time_basis'],metric_scope=settings['metric_scope'])
    verify();check_baseline(model);save(out/'suite_result.json',summary)
    lines=[status,f'frames/case={count}; seed303; prior_joint={prior_result["status"]}',
        'Pose order: x,y,z,roll,yaw,pitch. Translation m; angles degrees; per-axis Gaussian standard deviations.']
    lines += [f"{n}: AP70={r['ap70']:.6f}; vs_clean_pp={r['change_vs_clean_pp']:+.6f}; vs_ego_pp={r['change_vs_ego_pp']:+.6f}" for n,r in cases.items()]
    lines += ['Native CoSDH BEV remains 2D; late boxes use full 4x4. No model redesign.',
        settings['metric_scope'],
        'Point estimates from one seed; below ego means no AP70 cooperative gain on this set, not a safety certification.',
        'Discrete saved-frame age, no continuous-time network interpretation; representative joint groups, not a full six-factor factorial design.']
    (out/'conclusions.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('zero/planar_compat_bitwise:',count,count,'prior_joint:',prior_result['status'],flush=True);print(status,out/'suite_result.json',flush=True)
    if status=='SIXDOF_REFERENCE_FAILED':raise AssertionError('Prior baseline differs; results preserved')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('smoke','full','all'),default='smoke');p.add_argument('--plan-only',action='store_true')
    p.add_argument('--upstream-root',type=Path,default=HERE.parents[2]/'CoSDH-main');p.add_argument('--model-dir',type=Path);p.add_argument('--output-dir',type=Path)
    p.add_argument('--prior-joint-summary',type=Path,default=HERE.parent/'joint_spatiotemporal_v1/runs/full_20261206_212103/suite_result.json');args=p.parse_args()
    verify();settings=read(HERE/'settings.json')
    if args.plan_only:
        for stage in (('smoke','full') if args.stage=='all' else (args.stage,)):
            rows=stage_plan(settings,stage);print(stage,'cases:',len(rows),'frames/case:',settings['smoke_frames'] if stage=='smoke' else settings['expected_full_frames'])
            for c in rows:print(c['name'],'age_frames:',c['age'],'std:',c['std'])
        return
    upstream=args.upstream_root.resolve();model=(args.model_dir or upstream/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18').resolve();preflight(args.stage);check_baseline(model)
    out=(args.output_dir or HERE/'runs'/(args.stage+'_'+stamp())).resolve()
    with suite_lock():
        if args.stage=='all':
            out.mkdir(parents=True,exist_ok=False)
            for stage in ('smoke','full'):run_suite(stage,out/stage,upstream,model,args.prior_joint_summary.resolve())
            save(out/'pipeline_result.json',dict(status='SIXDOF_PIPELINE_OK',smoke=str(out/'smoke/suite_result.json'),full=str(out/'full/suite_result.json')))
            print('SIXDOF_PIPELINE_OK',out,flush=True)
        else:run_suite(args.stage,out,upstream,model,args.prior_joint_summary.resolve())


if __name__=='__main__':main()
