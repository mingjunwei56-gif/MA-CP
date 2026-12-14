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
    return [('clean','collaborative',None),('ego','ego',None),('zero','collaborative',0)]+[(f'age_{k}','collaborative',k) for k in (1,2,3,5)]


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
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,MPLBACKEND='Agg',PYTHONHASHSEED='0')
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
    frame_hash=None;frame_count=None
    for name,mode,age in plan:
        cmd=[sys.executable,str(HERE/'evaluate.py'),'--upstream-root',str(upstream),
             '--model_dir',str(model),'--epoch','26','--mode',mode,'--frames',
             '10' if a.stage=='smoke' else '0','--output-dir',str(out/name)]
        if age is not None:cmd+=['--age-delay',str(age)]
        if a.stage=='smoke' or name in ('clean','zero'):cmd+=['--save-frame-diagnostics']
        print('Running:',name,flush=True)
        with (out/f'{name}.log').open('w') as log:
            status=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if status:raise RuntimeError(f'{name} failed; see {out/name}.log')
        r=json.loads((out/name/'result.json').read_text());results[name]=r
        if gt is None:gt=r['gt_sha256']
        if r['gt_sha256']!=gt:raise AssertionError('GT/frame set changed')
        if frame_hash is None:frame_hash=r['frame_indices_sha256'];frame_count=r['completed_frames']
        if r['frame_indices_sha256']!=frame_hash or r['completed_frames']!=frame_count:raise AssertionError('Common frames changed')
        if name=='zero':verify_zero(out,r['completed_frames'])
        if age is not None:
            audit=[json.loads(line) for line in (out/name/'age_audit.jsonl').read_text().splitlines()]
            assert len(audit)==frame_count
            assert all(x['frame']-x['history_frame']==age for x in audit)
        print(f"PASS {name}: frames={r['completed_frames']} AP50={r['ap50']:.6f} AP70={r['ap70']:.6f}",flush=True)
        (out/'partial_results.json').write_text(json.dumps(results,indent=2))
    clean=results['clean']['ap70'];ego=results['ego']['ap70']
    summary=dict(status='AGE_ONLY_'+a.stage.upper()+'_OK',gt_sha256=gt,
        frame_indices_sha256=frame_hash,completed_frames_per_case=frame_count,
        prediction_storage='One predictions.zip per diagnostic case; NPZ arrays unchanged; no per-frame files.',
        zero_predictions_verified_frames=results['zero']['completed_frames'],
        cases={k:dict(ap50=v['ap50'],ap70=v['ap70'],change_pp=(v['ap70']-clean)*100,
            gain_retention=(v['ap70']-ego)/(clean-ego) if clean!=ego else None) for k,v in results.items()},
        scope='Current ego/GT; common scene margin5; remote intermediate/supply/late observations delayed together in sample frames. Original range gate on mixed-time poses retained; not a fixed-link isolated motion test. No loss/noise/network/compensation. Single seed303.')
    (out/'suite_result.json').write_text(json.dumps(summary,indent=2))
    print(summary['status'],out/'suite_result.json')


if __name__=='__main__':main()
