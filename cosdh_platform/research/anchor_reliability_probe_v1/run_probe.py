"""Measure new observable reliability features; labels only compare afterward."""
import argparse
import csv
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

import numpy as np
from spatial_probe import probe

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'anchor_position_v1/analysis_v1'))
from analyze_positions import analyze as verify_evidence
from position_release import sha

FEATURES=('available_folds','heldout_pair_fraction','weighted_heldout_relative_gain','positive_heldout_fold_fraction','source_origin_update_std_m','yaw_update_std_deg')


def describe(rows,key):
    values=[r['features'][key] for r in rows if r['features'][key] is not None]
    return dict(count=len(values),min=min(values),median=statistics.median(values),max=max(values)) if values else dict(count=0,min=None,median=None,max=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path);args=parser.parse_args()
    source=args.input_dir.resolve();evidence,_=verify_evidence(source);folder=source/'bev_supported'
    records=[json.loads(x) for x in (folder/'capture_frames.jsonl').read_text(encoding='utf-8').splitlines()]
    out=args.output_dir or HERE/'runs'/('probe_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False)
    rows=[]
    with ZipFile(folder/'correspondences.zip') as archive:
        for row in records:
            ctx=row['context']
            with np.load(BytesIO(archive.read(row['arrays_member'])),allow_pickle=False) as a:
                # ALL original mutual matches; never preselect the full-data
                # RANSAC inliers for holdout. No clean pose/error in features.
                matches=a['matches']
                features=probe(a['sx'][matches[:,0]],a['tx'][matches[:,1]],a['initial'],seed=303+ctx['frame']*4)
            # Existing offline outcomes are read ONLY after feature extraction.
            before=row['metric_before']['xy_m'];after=row['metric_after']['xy_m']
            accepted=row['registration']['accepted']
            label='accepted_xy_worsened' if accepted and after>before+1e-9 else 'accepted_xy_improved' if accepted and after<before-1e-9 else 'other'
            rows.append(dict(condition=ctx['condition'],frame=ctx['frame'],sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],
                original_accepted=accepted,offline_label=label,xy_before_m=before,xy_after_m=after,features=features))
    groups={label:[r for r in rows if r['offline_label']==label] for label in ('accepted_xy_worsened','accepted_xy_improved','other')}
    statistics_by_group={label:{key:describe(part,key) for key in FEATURES} for label,part in groups.items()}
    overlap={}
    for key in FEATURES:
        a=statistics_by_group['accepted_xy_worsened'][key];b=statistics_by_group['accepted_xy_improved'][key]
        overlap[key]=max(a['min'],b['min'])<=min(a['max'],b['max']) if a['count'] and b['count'] else None
    for name,digest in evidence['source_sha256'].items():
        if sha(source/name)!=digest:raise AssertionError('Original evidence changed')
    report=dict(status='SPATIAL_RELIABILITY_PROBE_COMPLETED',source=str(source),source_sha256=evidence['source_sha256'],
        config=dict(blocks='source-local median XY quadrants',min_heldout=2,seed='303+frame*4+fold',loss='Huber point distance,delta0.75m',fit='Original256-trial consensus/refit/gates on training pairs only'),
        group_counts={label:len(part) for label,part in groups.items()},statistics=statistics_by_group,marginal_ranges_overlap=overlap,
        frames=rows,threshold_selected=False,online_decision_changed=False,trained_network=False,
        code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        scope='Same20-frame preliminary diagnostic, with source-only spatial partitions and training-only fits. Original correspondence generation precedes partition. Current clean/noisy conditions confound error labels; no statistical equivalence, calibrated confidence, AP or deployment proof. A shared systematic offset may generalize across all blocks and remain wrong.')
    (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    flat=[dict(condition=r['condition'],frame=r['frame'],original_accepted=r['original_accepted'],offline_label=r['offline_label'],
        xy_before_m=r['xy_before_m'],xy_after_m=r['xy_after_m'],**{key:r['features'][key] for key in FEATURES}) for r in rows]
    with (out/'features.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for label,part in groups.items():
        score=statistics_by_group[label]['weighted_heldout_relative_gain']
        print(label,'count:',len(part),'heldout_gain min/median/max:',score['min'],score['median'],score['max'])
    print('marginal_ranges_overlap:',overlap)
    print(report['status'],out/'result.json')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
