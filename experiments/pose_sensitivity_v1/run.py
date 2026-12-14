"""Fixed CoSDH pose-only pilot and predeclared single-factor scan."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
import numpy as np
from prediction_archive import verify_archives

HERE=Path(__file__).resolve().parent
LEVELS=(.1,.2,.5,1.,2.)


def cases(stage):
    base=[('clean','collaborative',None,None,None),('ego','ego',None,None,None),
          ('zero','collaborative',0.,0.,303)]
    if stage=='smoke':
        return base+[('xy_02_s303','collaborative',.2,0.,303),
                     ('yaw_02_s303','collaborative',0.,.2,303)]
    return base+[(f'{axis}_{v:g}_s{s}','collaborative',v if axis=='xy' else 0.,
                  v if axis=='yaw' else 0.,s)
                 for axis in ('xy','yaw') for v in LEVELS for s in (303,304,305)]


def verify_release():
    m=json.loads((HERE/'manifest.json').read_text(encoding='utf8'))
    for name,h in m.items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=h:
            raise ValueError('Release differs: '+name)


def verify_zero(out,count):
    verify_archives(out/'clean/predictions.zip',out/'zero/predictions.zip',count)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['smoke','full'],default='smoke')
    p.add_argument('--upstream-root',type=Path,default=HERE.parents[2]/'CoSDH-main')
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--output-dir',type=Path);p.add_argument('--plan-only',action='store_true')
    a=p.parse_args();verify_release()
    upstream=a.upstream_root.resolve()
    model=(a.model_dir or upstream/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18').resolve()
    plan=cases(a.stage)
    if a.plan_only:
        print(json.dumps(dict(stage=a.stage,cases=plan),indent=2));return
    if hasattr(os,'statvfs'):
        fs=os.statvfs(HERE)
        minimum=600 if a.stage=='full' else 100
        if fs.f_files and fs.f_favail<minimum:
            raise RuntimeError(f'Insufficient free inodes: {fs.f_favail}; need at least {minimum}. No run started.')
    # Reserve GPU1 by UUID; fail rather than silently taking GPU0.
    gpu='GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,MPLBACKEND='Agg')
    if not model.is_dir():raise FileNotFoundError(model)
    cfg=model/'config.yaml';weight=model/'net_epoch26.pth'
    expected={cfg:'ccd0adba7b66129ab7d3b8f6a3eec206ec7e7a0d441691b067a856b101c19afd',
              weight:'2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2'}
    for f,h in expected.items():
        digest=hashlib.sha256()
        with f.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        if digest.hexdigest()!=h:raise ValueError('Baseline mismatch: '+str(f))
    out=(a.output_dir or HERE/'runs'/f'{a.stage}_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'plan.json').write_text(json.dumps(dict(stage=a.stage,cases=plan,baseline={str(k):v for k,v in expected.items()}),indent=2))
    results={};gt=None
    for name,mode,xy,yaw,seed in plan:
        cmd=[sys.executable,str(HERE/'evaluate.py'),'--upstream-root',str(upstream),
             '--model_dir',str(model),'--epoch','26','--mode',mode,'--frames',
             '10' if a.stage=='smoke' else '0','--output-dir',str(out/name)]
        if xy is not None:
            cmd+=['--pose-error','--position-std',str(xy),'--yaw-std',str(yaw),'--pose-seed',str(seed)]
        if a.stage=='smoke' or name in ('clean','zero'):cmd+=['--save-frame-diagnostics']
        print('Running:',name,flush=True)
        with (out/f'{name}.log').open('w') as log:
            status=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if status:raise RuntimeError(f'{name} failed; see {out/name}.log')
        r=json.loads((out/name/'result.json').read_text());results[name]=r
        if gt is None:gt=r['gt_sha256']
        if r['gt_sha256']!=gt:raise AssertionError('GT/frame set changed')
        if a.stage=='full' and r['completed_frames']!=2170:raise AssertionError('Expected2170 frames')
        if name=='zero':verify_zero(out,r['completed_frames'])
        if xy is not None and (xy==0 or yaw==0):
            for line in (out/name/'pose_audit.jsonl').read_text().splitlines():
                for e in json.loads(line)['remote_errors'].values():
                    if xy==0 and (e['dx_m']!=0 or e['dy_m']!=0):raise AssertionError('Unexpected translation')
                    if yaw==0 and e['dyaw_deg']!=0:raise AssertionError('Unexpected yaw')
        print(f"PASS {name}: frames={r['completed_frames']} AP50={r['ap50']:.6f} AP70={r['ap70']:.6f}",flush=True)
        (out/'partial_results.json').write_text(json.dumps(results,indent=2))
    clean=results['clean']['ap70'];ego=results['ego']['ap70']
    summary=dict(status='POSE_ONLY_'+a.stage.upper()+'_OK',gt_sha256=gt,
        prediction_storage='One predictions.zip per diagnostic case; NPZ arrays unchanged; no per-frame files.',
        zero_predictions_verified_frames=results['zero']['completed_frames'],
        cases={k:dict(ap50=v['ap50'],ap70=v['ap70'],change_pp=(v['ap70']-clean)*100,
            gain_retention=(v['ap70']-ego)/(clean-ego) if clean!=ego else None) for k,v in results.items()},
        scope='Original fixed inference and content. Remote alignment error only; links/GT/local voxels unchanged. No transport, delay, cache, correction, compression or scheduler added. Gaussian iid world x/y per axis and yaw in degrees. Sensitivity variables, not device specifications.')
    (out/'suite_result.json').write_text(json.dumps(summary,indent=2))
    if a.stage=='full':
        groups=[]
        for axis in ('xy','yaw'):
            for level in LEVELS:
                vals=[results[f'{axis}_{level:g}_s{s}']['ap70'] for s in (303,304,305)]
                groups.append(dict(factor=axis,sigma=level,seeds=[303,304,305],
                    ap70=vals,mean=float(np.mean(vals)),sample_std=float(np.std(vals,ddof=1)),
                    mean_change_pp=(float(np.mean(vals))-clean)*100,
                    mean_gain_retention=(float(np.mean(vals))-ego)/(clean-ego) if clean!=ego else None))
        (out/'factor_summary.json').write_text(json.dumps(groups,indent=2))
    print(summary['status'],out/'suite_result.json')


if __name__=='__main__':main()
