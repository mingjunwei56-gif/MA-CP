"""Synchronous10-frame position-only ablation, with original v1 replay guard."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

import numpy as np
from positions import SETTINGS
from position_adapter import PositionAdapter,METHODS
from position_release import HERE,PARENT,verify,verify_reference,read,sha


def pilot_locals(pilot):
    frame=sys._getframe(1)
    while frame is not None:
        if frame.f_code is pilot.main.__code__:return frame.f_locals
        frame=frame.f_back
    raise AssertionError('Original pilot frame not found')


def position_context(pilot):
    values=pilot_locals(pilot)
    return dict(condition=values['condition'],frame=values['index'],ids=list(values['batch']['ego']['cav_id_list']),bounds=list(values['bounds']))


def capture_context(pilot,frame):
    if frame.f_code is not pilot.main.__code__:raise AssertionError('Original registration caller differs')
    values=frame.f_locals
    return dict(condition=values['condition'],frame=values['index'],sender_id=str(values['ids'][values['agent']]),
        receiver_id=str(values['ids'][0]),lidar_range=list(values['bounds']),receiver_raw_anchors=values['local'][0])


def verify_baseline(source,output):
    old_lines=(source/'frames.jsonl').read_bytes().splitlines(keepends=True)
    expected=b''.join(line for line in old_lines if json.loads(line)['condition'] in ('clean_age0','noisy_age0'))
    if (output/'frames.jsonl').read_bytes()!=expected:raise AssertionError('Original synchronous frame records differ')
    original,new=read(source/'result.json'),read(output/'result.json')
    if set(new['results'])!={'clean_age0','noisy_age0'}:raise AssertionError('Unexpected conditions')
    for condition,result in new['results'].items():
        if result!=original['results'][condition]:raise AssertionError('Original aggregate differs: '+condition)
    for file in output.glob('*_summary.bin'):
        if file.read_bytes()!=(source/file.name).read_bytes():raise AssertionError('Original packet differs: '+file.name)
    return len(expected.splitlines())


def verify_support(control,geometry):
    ca=[json.loads(x) for x in (control/'geometry_support.jsonl').read_text(encoding='utf-8').splitlines()]
    ga=[json.loads(x) for x in (geometry/'geometry_support.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(ca)!=len(ga):raise AssertionError('Support row count differs')
    with ZipFile(control/'geometry_support.zip') as czip,ZipFile(geometry/'geometry_support.zip') as gzip:
        for c,g in zip(ca,ga):
            for key in ('condition','frame','agent_id','base_count','supported_count','output_count','candidate_voxels'):
                if c[key]!=g[key]:raise AssertionError('Support/coverage differs: '+key)
            with np.load(BytesIO(czip.read(c['arrays_member'])),allow_pickle=False) as a,np.load(BytesIO(gzip.read(g['arrays_member'])),allow_pickle=False) as b:
                if set(a.files)!=set(b.files) or any(not np.array_equal(a[key],b[key]) for key in a.files):
                    raise AssertionError('Selected geometry/indices/descriptors changed between methods')
    return len(ca)


def summarize_capture(out):
    records=[json.loads(x) for x in (out/'capture_frames.jsonl').read_text(encoding='utf-8').splitlines()]
    rmses={};biases={};nearest_medians={};visible_counts={}
    from registration import project
    with ZipFile(out/'correspondences.zip') as archive:
        for row in records:
            name=row['context']['condition']
            with np.load(BytesIO(archive.read(row['arrays_member'])),allow_pickle=False) as a:
                projected=project(a['sx'],a['evaluation_only_clean_transform'])
                bounds=np.asarray(row['context']['lidar_range'],dtype=float)
                inside=((projected>=bounds[:2])&(projected<=bounds[3:5])).all(axis=1)
                visible_counts.setdefault(name,[]).append(int(inside.sum()))
                if inside.any() and len(a['tx']):
                    nearest=np.linalg.norm(projected[inside,None,:]-a['tx'][None,:,:],axis=2).min(axis=1)
                    nearest_medians.setdefault(name,[]).append(float(np.median(nearest)))
                mask=a['actual_refit_inlier_mask'];m=a['matches']
                if not mask.any():continue
                residual=a['tx'][m[mask,1]]-project(a['sx'][m[mask,0]],a['evaluation_only_clean_transform'])
                rmses.setdefault(name,[]).append(float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))))
                biases.setdefault(name,[]).append(float(np.linalg.norm(residual.mean(axis=0))))
    result=read(out/'result.json')['results']
    supports=[json.loads(x) for x in (out/'geometry_support.jsonl').read_text(encoding='utf-8').splitlines()]
    for condition,row in result.items():
        part=[x for x in supports if x['condition']==condition]
        row.update(mean_local_anchor_count=statistics.mean(x['output_count'] for x in part),
            mean_geometry_supported_fraction=statistics.mean(x['supported_count']/x['base_count'] if x['base_count'] else 0. for x in part),
            fit_available_agent_frames=len(rmses.get(condition,[])),
            median_true_pose_inlier_rmse_m=statistics.median(rmses[condition]) if condition in rmses else None,
            median_true_pose_inlier_bias_m=statistics.median(biases[condition]) if condition in biases else None,
            median_true_pose_all_anchor_nearest_m=statistics.median(nearest_medians[condition]) if condition in nearest_medians else None,
            mean_source_anchors_inside_receiver_range=statistics.mean(visible_counts.get(condition,[0])),
            mean_added_application_bytes=(row['unicast_summary_bytes']+row['returned_correction_bytes'])/row['checked_agent_frames'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=('plan','smoke'),default='plan')
    parser.add_argument('--source-run',type=Path,default=PARENT/'runs/smoke_20261207_022644')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();release=verify()
    if args.task=='plan':
        print('3 methods: original BEV / same supported subset / same descriptors with observed-point XY.')
        print('Only clean_age0 and noisy_age0,10 common frames each,seed303. No training,AP or temporal compensation.')
        return
    if os.environ.get('PYTHONHASHSEED')!='0':
        os.execve(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED='0'))
    source=args.source_run.resolve();reference=verify_reference(source)
    sys.path.insert(0,str(PARENT));sys.path.insert(0,str(PARENT/'capture_v1'))
    import run_geometry as pilot
    from recorder import CaptureAdapter
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Position smoke requires server CUDA; no model/output created')
    root=(args.output_dir or HERE/'runs'/('smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    root.mkdir(parents=True,exist_ok=False)
    (root/'plan.json').write_text(json.dumps(dict(release_sha256=release,source_reference=reference,
        methods=METHODS,geometry_settings=SETTINGS,conditions=['clean_age0','noisy_age0'],frames_each=10,seed=303,
        training=False,AP_evaluated=False),indent=2)+'\n',encoding='utf-8')
    original_conditions=pilot.CONDITIONS;original_argv=sys.argv
    reports={};baseline_verified=0
    try:
        pilot.CONDITIONS=[row for row in original_conditions if row[0] in ('clean_age0','noisy_age0')]
        for method in METHODS:
            output=root/method
            print('Running:',method,flush=True)
            positions=PositionAdapter(pilot,method,output,lambda:position_context(pilot))
            sys.argv=[str(PARENT/'run_geometry.py'),'--task','smoke','--output-dir',str(output)]
            with (root/(method+'.log')).open('x',encoding='utf-8') as log,redirect_stdout(log),positions.installed():
                recorder=CaptureAdapter(pilot,output,lambda frame:capture_context(pilot,frame))
                with recorder.installed():pilot.main()
            if method=='bev_reference':baseline_verified=verify_baseline(source,output)
            reports[method]=summarize_capture(output)
        support_verified=verify_support(root/'bev_supported',root/'geometry_position')
        verify_reference(source);verify()
    except BaseException:
        (root/'failed.txt').write_text('Not accepted. Inspect traceback and method logs. Original evidence/algorithm preserved.\n',encoding='utf-8')
        raise
    finally:
        pilot.CONDITIONS=original_conditions;sys.argv=original_argv
    for condition in ('clean_age0','noisy_age0'):
        a=reports['bev_supported'][condition];b=reports['geometry_position'][condition]
        if a['mean_local_anchor_count']!=b['mean_local_anchor_count'] or a['mean_added_application_bytes']!=b['mean_added_application_bytes']:
            raise AssertionError('Supported subset position comparison is not count/byte matched')
    result=dict(status='ANCHOR_POSITION_ABLATION_COMPLETED',results=reports,
        original_sync_agent_frames_bytewise_verified=baseline_verified,support_agent_frames_bitwise_verified=support_verified,
        scope='Geometry position grounding ablation only. BEV-supported vs observed-point positions share identical base anchor IDs and descriptors, same count/bytes, same registration gates. Position changes can change matches/RANSAC consensus. Highest retained local point is not a proven repeatable/static landmark. No AP, training, radio or net communication saving claim.')
    (root/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for method,conditions in reports.items():
        for condition,row in conditions.items():
            residual=row['median_true_pose_inlier_rmse_m']
            residual='None' if residual is None else f'{residual:.6f}'
            nearest=row['median_true_pose_all_anchor_nearest_m'];nearest='None' if nearest is None else f'{nearest:.6f}'
            print(f"{method}/{condition}: accepted={row['accepted']}/{row['checked_agent_frames']} xy={row['mean_xy_before_m']:.6f}->{row['mean_xy_after_m']:.6f} yaw={row['mean_yaw_before_deg']:.6f}->{row['mean_yaw_after_deg']:.6f} true_inlier_RMSE={residual} true_nearest={nearest} anchors={row['mean_local_anchor_count']:.1f} bytes={row['mean_added_application_bytes']:.1f}")
    print('original_sync_bitwise:',baseline_verified,'supported_subset_bitwise:',support_verified)
    print(result['status'],root/'comparison.json',flush=True)


if __name__=='__main__':main()
