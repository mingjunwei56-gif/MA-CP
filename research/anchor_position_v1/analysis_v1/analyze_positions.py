"""Existing position-ablation evidence: signed bias and rectangular-range support.

No CoSDH forward, RANSAC replay, gate search, new pose estimator or training.
"""
import argparse
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

import numpy as np

EXPERIMENT=Path(__file__).resolve().parent.parent
PILOT=EXPERIMENT.parent/'anchor_summary_v1'
sys.path.insert(0,str(EXPERIMENT))
sys.path.insert(0,str(PILOT/'capture_v1/analysis_v1'))
from position_release import verify,read,sha
from run_positions import verify_support,summarize_capture
from position_adapter import METHODS
from positions import SETTINGS as GEOMETRY_SETTINGS
from analyze_correspondences import inspect_arrays
from registration import project


def check(value,message):
    if not value:raise ValueError(message)


def equal(a,b,label):
    if isinstance(a,dict):
        check(isinstance(b,dict) and set(a)==set(b),'Keys differ: '+label)
        for key in a:equal(a[key],b[key],label+':'+key)
    elif type(a) is float:
        check(isinstance(b,(int,float)) and math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-10),'Numeric differs: '+label)
    else:check(a==b,'Value differs: '+label)


def bias_summary(vectors):
    a=np.array(vectors,dtype=float).reshape(-1,2)
    if not len(a):return dict(count=0,mean_dx_m=None,mean_dy_m=None,mean_vector_norm_m=None,directional_coherence=None)
    lengths=np.linalg.norm(a,axis=1);mean=a.mean(0)
    return dict(count=len(a),mean_dx_m=float(mean[0]),mean_dy_m=float(mean[1]),mean_vector_norm_m=float(np.linalg.norm(mean)),
        directional_coherence=float(np.linalg.norm(mean)/lengths.mean()) if lengths.mean()>1e-12 else 0.)


def coverage(xy,keep,transform,bounds):
    """Retained anchors within overlapping rectangles, not co-visible objects."""
    projected=project(xy,transform);bounds=np.array(bounds)
    inside=((projected>=bounds[:2])&(projected<=bounds[3:5])).all(axis=1)
    retained=int(inside[keep].sum())
    return dict(base_count=len(xy),retained_count=len(keep),base_inside_other_range=int(inside.sum()),
        retained_inside_other_range=retained,range_overlap_retention_fraction=retained/int(inside.sum()) if inside.any() else None)


def relative_grounding_shift(source_original,source_grounded,target_original,target_grounded,matches,mask,truth):
    if not mask.any():return dict(count=0,mean_dx_m=None,mean_dy_m=None,mean_vector_norm_m=None,directional_coherence=None)
    m=matches[mask]
    displacement=(target_grounded[m[:,1]]-target_original[m[:,1]])-(source_grounded[m[:,0]]-source_original[m[:,0]])@truth[:2,:2].T
    return bias_summary(displacement)


def support_records(folder):
    rows=[json.loads(x) for x in (folder/'geometry_support.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    result={}
    with ZipFile(folder/'geometry_support.zip') as archive:
        check(archive.testzip() is None,'Corrupt geometry support archive')
        check(len(set(r['arrays_member'] for r in rows))==len(rows) and set(archive.namelist())=={r['arrays_member'] for r in rows},'Support member set differs')
        for r in rows:
            key=(r['condition'],r['frame'],r['agent_id']);check(key not in result,'Duplicate support route')
            with np.load(BytesIO(archive.read(r['arrays_member'])),allow_pickle=False) as a:
                arrays={k:a[k].copy() for k in a.files}
            keep=arrays['base_indices']
            check(keep.dtype.kind in 'iu' and len(np.unique(keep))==len(keep),'Invalid support indices')
            check(not len(keep) or ((keep>=0).all() and (keep<len(arrays['base_xy'])).all()),'Support index out of range')
            check(np.array_equal(arrays['base_xy'][keep],arrays['original_xy']) and np.array_equal(arrays['base_descriptors'][keep],arrays['descriptors']),'Supported values differ from original subset')
            check(np.array_equal(arrays['geometry_xyz'][:,:2],arrays['geometry_xy']),'Geometry XY/XYZ differs')
            check(len(keep)==r['supported_count'] and len(arrays['base_xy'])==r['base_count'],'Support counts differ')
            result[key]=(r,arrays)
    return result


def analyze(root):
    root=Path(root).resolve();release=verify();plan=read(root/'plan.json');comparison=read(root/'comparison.json')
    reference=read(Path(__file__).resolve().parent/'baseline_reference.json')
    check(comparison['status']=='ANCHOR_POSITION_ABLATION_COMPLETED','Experiment incomplete')
    check(plan['release_sha256']==release and plan['methods']==list(METHODS),'Experiment release/methods differ')
    check(plan['seed']==303 and plan['frames_each']==10 and plan['conditions']==['clean_age0','noisy_age0'] and plan['training'] is False and plan['AP_evaluated'] is False,'Settings differ')
    check(plan['geometry_settings']==GEOMETRY_SETTINGS and plan['source_reference']==read(EXPERIMENT/'reference.json'),'Geometry/reference settings differ')
    check(comparison['original_sync_agent_frames_bytewise_verified']==20 and comparison['support_agent_frames_bitwise_verified']==40,'Recorded identity counts differ')
    check(sha(root/'bev_reference/frames.jsonl')==reference['sync_frames_sha256'],'Original synchronous frame bytes differ')
    for name,digest in reference['summary_sha256'].items():check(sha(root/'bev_reference'/name)==digest,'Original summary packet differs')
    for condition,row in read(root/'bev_reference/result.json')['results'].items():equal(row,reference['results'][condition],'original:'+condition)
    check(verify_support(root/'bev_supported',root/'geometry_position')==40,'Same-subset record count differs')
    recomputed={};frames=[];coverage_rows=[];point_support={}
    for method in METHODS:
        folder=root/method;recomputed[method]=summarize_capture(folder)
        equal(recomputed[method],comparison['results'][method],method)
        point_support[method]=support_records(folder)
        records=[json.loads(x) for x in (folder/'capture_frames.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        original=[json.loads(x) for x in (folder/'frames.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        check(len(records)==len(original)==20,'Wrong recorded frame count')
        feature_id=read(folder/'provenance.json')['feature_id']
        with ZipFile(folder/'correspondences.zip') as archive:
            check(archive.testzip() is None,'Corrupt correspondence archive')
            expected={r[k] for r in records for k in ('arrays_member','actual_correction_packet_member')}
            check(set(archive.namelist())==expected,'Correspondence member set differs')
            for record,row in zip(records,original):
                ctx=record['context'];condition=ctx['condition'];frame=ctx['frame']
                check(all(ctx[k]==row[k] for k in ('condition','frame','sender_id','receiver_id')),'Capture route differs')
                check(all(record[k]==row[k] for k in ('registration','metric_before','metric_after')),'Capture audit differs')
                with np.load(BytesIO(archive.read(record['arrays_member'])),allow_pickle=False) as loaded:a={k:loaded[k].copy() for k in loaded.files}
                feedback=(folder/f'{condition}_frame{frame}_summary.bin').read_bytes()
                inspected,_=inspect_arrays(a,record,row,feedback,archive.read(record['actual_correction_packet_member']),feature_id)
                truth=a['evaluation_only_clean_transform'];actual=a['actual_decoded_corrected_transform']
                translation_error=actual[:2,3]-truth[:2,3]
                theta=lambda t:np.arctan2(t[1,0],t[0,0])
                yaw_error=float(np.degrees((theta(actual)-theta(truth)+np.pi)%(2*np.pi)-np.pi))
                source_support=point_support[method][(condition,frame,ctx['sender_id'])][1]
                target_support=point_support[method][(condition,frame,ctx['receiver_id'])][1]
                if method!='bev_reference':
                    expected_source=source_support['geometry_xy'] if method=='geometry_position' else source_support['original_xy']
                    expected_target=target_support['geometry_xy'] if method=='geometry_position' else target_support['original_xy']
                    expected_desc=source_support['descriptors'];expected_target_desc=target_support['descriptors']
                    check(np.array_equal(a['sx'],expected_source),'Actual source is not the declared position representation')
                else:
                    check(np.array_equal(a['sx'],source_support['base_xy']),'Original source proposal differs')
                    expected_target=target_support['base_xy'];expected_desc=source_support['base_descriptors'];expected_target_desc=target_support['base_descriptors']
                check(np.array_equal(a['sd'],expected_desc) and np.array_equal(a['receiver_raw_xy'],expected_target) and np.array_equal(a['receiver_raw_desc'],expected_target_desc),'Actual descriptor/receiver proposal differs')
                source_coverage=coverage(source_support['base_xy'],source_support['base_indices'],truth,ctx['lidar_range'])
                receiver_coverage=coverage(target_support['base_xy'],target_support['base_indices'],np.linalg.inv(truth),ctx['lidar_range'])
                source_actual=coverage(a['sx'],np.arange(len(a['sx'])),truth,ctx['lidar_range'])['base_inside_other_range']
                receiver_actual=coverage(a['receiver_raw_xy'],np.arange(len(a['receiver_raw_xy'])),np.linalg.inv(truth),ctx['lidar_range'])['base_inside_other_range']
                for role,value in (('sender',source_coverage),('receiver',receiver_coverage)):
                    coverage_rows.append(dict(method=method,condition=condition,frame=frame,role=role,
                        actual_output_inside_other_range=source_actual if role=='sender' else receiver_actual,**value))
                shift=relative_grounding_shift(source_support['original_xy'],source_support['geometry_xy'],target_support['original_xy'],target_support['geometry_xy'],
                    a['matches'],a['actual_refit_inlier_mask'],truth) if method!='bev_reference' else bias_summary([])
                r=inspected['true_pose_residual_fit_inliers']
                frames.append(dict(method=method,condition=condition,frame=frame,sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],
                    accepted=row['registration']['accepted'],reason=row['registration']['reason'],
                    xy_before_m=row['metric_before']['xy_m'],xy_after_m=row['metric_after']['xy_m'],
                    signed_error_dx_m=float(translation_error[0]),signed_error_dy_m=float(translation_error[1]),signed_yaw_error_deg=yaw_error,
                    yaw_after_deg=row['metric_after']['yaw_deg'],true_pose_inlier_rmse_m=r['rmse_m'],
                    true_pose_inlier_residual_mean_dx_m=r['mean_dx_m'],true_pose_inlier_residual_mean_dy_m=r['mean_dy_m'],
                    source_anchors=len(a['sx']),receiver_anchors=len(a['tx']),
                    actual_source_anchors_inside_receiver_range=source_actual,actual_receiver_anchors_inside_sender_range=receiver_actual,
                    source_support_inside_receiver_range=source_coverage['retained_inside_other_range'],
                    source_original_inside_receiver_range=source_coverage['base_inside_other_range'],
                    grounding_relative_shift_mean_dx_m=shift['mean_dx_m'],grounding_relative_shift_mean_dy_m=shift['mean_dy_m'],
                    grounding_relative_shift_mean_norm_m=shift['mean_vector_norm_m']))
    for condition in ('clean_age0','noisy_age0'):
        equal(recomputed['bev_supported'][condition]['mean_added_application_bytes'],recomputed['geometry_position'][condition]['mean_added_application_bytes'],'equal-budget')
    summaries={}
    for method in METHODS:
        summaries[method]={}
        for condition in ('clean_age0','noisy_age0'):
            part=[r for r in frames if r['method']==method and r['condition']==condition]
            c=[r for r in coverage_rows if r['method']==method and r['condition']==condition]
            summaries[method][condition]=dict(pose_error_vector=bias_summary([[r['signed_error_dx_m'],r['signed_error_dy_m']] for r in part]),
                accepted_pose_error_vector=bias_summary([[r['signed_error_dx_m'],r['signed_error_dy_m']] for r in part if r['accepted']]),
                mean_sender_anchors=statistics.mean(r['source_anchors'] for r in part),mean_receiver_anchors=statistics.mean(r['receiver_anchors'] for r in part),
                mean_signed_yaw_error_deg=statistics.mean(r['signed_yaw_error_deg'] for r in part),
                range_overlap_support={role:dict(base_inside_total=sum(x['base_inside_other_range'] for x in c if x['role']==role),
                    rule_supported_inside_total=sum(x['retained_inside_other_range'] for x in c if x['role']==role),
                    actual_output_inside_total=sum(x['actual_output_inside_other_range'] for x in c if x['role']==role)) for role in ('sender','receiver')})
    fingerprints={p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file()}
    report=dict(status='ANCHOR_POSITION_EXISTING_ANALYSIS_OK',source=str(root),source_sha256=fingerprints,
        original_sync_frames_verified=20,supported_local_agent_records_verified=40,recomputed_results=recomputed,summaries=summaries,frames=frames,
        scope='Existing60 recorded agent-frame geometry analysis only. No model/RANSAC/optimization. Signed bias is receiver-local over one short segment, not a calibrated distribution. Range overlap is rectangular grid overlap, not actual co-visibility. Relative grounding shift is evaluated on each method original fit pairs, not a global causal decomposition.',
        integrity_scope='Baseline bytes checked against downloaded v1 fingerprints. New capture/support archives checked structurally/CRC and recomputed; local hashes recorded, no separate server file-hash manifest was generated for these new archives.')
    return report,coverage_rows


def write_outputs(output,report,coverage_rows):
    output.mkdir(parents=True,exist_ok=False)
    (output/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for name,rows in (('per_frame_bias.csv',report['frames']),('range_overlap_support.csv',coverage_rows)):
        with (output/name).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['锚点位置来源：已有对应与覆盖诊断','', '未改方法/门限，未运行模型、RANSAC或训练。','']
    for method,conditions in report['summaries'].items():
        for condition,row in conditions.items():
            bias=row['pose_error_vector']
            lines += [method+'/'+condition,
                f"  最终位置误差向量均值=({bias['mean_dx_m']:.6f},{bias['mean_dy_m']:.6f})米；方向一致性={bias['directional_coherence']:.6f}。",
                f"  平均发送/接收锚点数={row['mean_sender_anchors']:.1f}/{row['mean_receiver_anchors']:.1f}。"]
            for role,c in row['range_overlap_support'].items():lines.append(f"  {role}：投影落入另一车网格的锚点，原集合{c['base_inside_total']}，当前输出集合{c['actual_output_inside_total']}；按原坐标基准索引，几何支持规则保留{c['rule_supported_inside_total']}。")
    lines += ['', '方向一致性只描述这段数据，不等于可部署误差先验。',
        '支持比例使用矩形传感范围，不证明真实共同可见；不能把覆盖减少与精度改善混为一谈。',
        '每帧grounding_relative_shift列描述同一对局部索引换坐标引入的相对偏移；两方法原内点集合可能不同，不能直接相加解释总损失。',
        '本工具不根据结果自动替换最高点规则或拟合校正权重。']
    (output/'平移偏差与覆盖诊断.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path);args=parser.parse_args()
    report,coverage_rows=analyze(args.input_dir)
    output=args.output_dir or args.input_dir.parent/(args.input_dir.name+'_analysis');write_outputs(output,report,coverage_rows)
    for method,conditions in report['summaries'].items():
        for condition,row in conditions.items():
            b=row['pose_error_vector'];print(method+'/'+condition,'mean_error_dx/dy:',round(b['mean_dx_m'],6),round(b['mean_dy_m'],6),'direction_coherence:',round(b['directional_coherence'],6),'sender/receiver_anchors:',round(row['mean_sender_anchors'],1),round(row['mean_receiver_anchors'],1))
    print(report['status'],output/'analysis.json')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
