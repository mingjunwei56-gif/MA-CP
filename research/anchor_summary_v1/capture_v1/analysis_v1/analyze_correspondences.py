"""Offline captured-correspondence geometry audit. No model or gate changes."""
import argparse
from collections import defaultdict
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile

CAPTURE=Path(__file__).resolve().parent.parent
PILOT=CAPTURE.parent
sys.path.insert(0,str(CAPTURE))
sys.path.insert(0,str(PILOT))
from capture_release import verify,sha
from anchors import decode_summary,encode_summary,decode_correction
from registration import matrix,project,mutual_matches,SETTINGS

TOL=1e-8


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def check(value,message):
    if not value:raise ValueError(message)


def same(a,b,message):
    import numpy as np
    check(np.asarray(a).shape==np.asarray(b).shape and np.allclose(a,b,atol=TOL,rtol=1e-10),message)


def error(t,truth):
    import numpy as np
    theta=lambda x:np.arctan2(x[1,0],x[0,0])
    angle=(theta(t)-theta(truth)+np.pi)%(2*np.pi)-np.pi
    return dict(xy_m=float(np.linalg.norm(t[:2,3]-truth[:2,3])),yaw_deg=float(abs(np.degrees(angle))))


def residual_stats(residual,mask):
    import numpy as np
    values=residual[mask]
    if not len(values):return dict(count=0,rmse_m=None,mean_dx_m=None,mean_dy_m=None,mean_vector_norm_m=None,directional_coherence=None)
    lengths=np.linalg.norm(values,axis=1);mean=values.mean(axis=0)
    return dict(count=len(values),rmse_m=float(np.sqrt(np.mean(np.sum(values**2,axis=1)))),
        mean_dx_m=float(mean[0]),mean_dy_m=float(mean[1]),mean_vector_norm_m=float(np.linalg.norm(mean)),
        directional_coherence=float(np.linalg.norm(mean)/lengths.mean()) if lengths.mean()>1e-12 else 0.)


def inspect_arrays(arrays,record,row,feedback,response,feature_id):
    import numpy as np
    a={k:np.array(v,copy=True) for k,v in arrays.items()}
    ctx=record['context'];audit=record['registration']
    for key in ('sx','sd','tx','td','initial','matches','actual_refit_inlier_mask','evaluation_only_clean_transform','actual_decoded_corrected_transform','receiver_raw_xy','receiver_raw_desc'):
        check(key in a,'Missing array: '+key)
    for key in ('sx','tx','receiver_raw_xy'):
        check(a[key].ndim==2 and a[key].shape[1]==2 and np.isfinite(a[key]).all(),'Invalid XY anchors')
    for xy,desc in (('sx','sd'),('tx','td'),('receiver_raw_xy','receiver_raw_desc')):
        check(a[desc].shape==(len(a[xy]),16) and np.isfinite(a[desc]).all(),'Invalid descriptor shape')
    n=len(a['matches']);matches=a['matches']
    check(matches.shape==(n,2) and matches.dtype.kind in 'iu','Invalid original matches')
    check(not n or ((matches>=0).all() and (matches[:,0]<len(a['sx'])).all() and (matches[:,1]<len(a['tx'])).all()),'Match index out of range')
    check(len(np.unique(matches[:,0]))==n and len(np.unique(matches[:,1]))==n,'Matches not mutual one-to-one')
    mask=a['actual_refit_inlier_mask']
    check(mask.dtype.kind=='b' and mask.shape==(n,),'Invalid original refit mask')
    for key in ('initial','evaluation_only_clean_transform','actual_decoded_corrected_transform'):
        check(a[key].shape==(4,4) and np.isfinite(a[key]).all(),'Invalid transform '+key)
        same(a[key][3],[0,0,0,1],'Homogeneous convention differs')
    same(a['initial'],row['initial_transform'],'Initial transform differs')
    meta,tx,td=decode_summary(feedback,receiver_id=ctx['receiver_id'],frame=ctx['frame'],feature_id=feature_id)
    same(a['tx'],tx,'Decoded receiver XY differs');same(a['td'],td,'Decoded receiver descriptor differs')
    raw_packet=encode_summary(a['receiver_raw_xy'],a['receiver_raw_desc'],receiver_id=ctx['receiver_id'],frame=ctx['frame'],time_ms=meta['time_ms'],feature_id=feature_id)
    check(raw_packet==feedback,'Raw receiver anchors cannot reproduce original packet')
    delta=decode_correction(response,feedback,sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],frame=ctx['frame'])
    check(delta.tolist()==row['decoded_delta'],'Actual correction packet differs')
    same(a['actual_decoded_corrected_transform'],matrix(delta)@a['initial'],'Applied transform differs')
    # Recompute only the deterministic correspondence rule, not RANSAC or a
    # replacement estimator. Saved original indices remain the audit source.
    check(np.array_equal(mutual_matches(a['sx'],a['sd'],a['tx'],a['td'],a['initial'],SETTINGS),matches),'Saved mutual matches cannot be reproduced')
    for key,t in (('metric_before',a['initial']),('metric_after',a['actual_decoded_corrected_transform'])):
        metrics=error(t,a['evaluation_only_clean_transform'])
        for name,value in metrics.items():
            check(math.isclose(value,row[key][name],abs_tol=TOL,rel_tol=1e-10),'Saved true error differs: '+key+':'+name)
    before=project(a['sx'][matches[:,0]],a['initial'])
    target=a['tx'][matches[:,1]]
    if 'a' in a:same(a['a'],before,'Original projected source differs')
    if 'b' in a:same(a['b'],target,'Original matched target differs')
    final_fit=record['actual_original_final_fit_available']
    check(final_fit==('proposed_delta' in audit),'Final fit availability differs')
    if final_fit:
        check(int(mask.sum())==audit['inliers'],'Final refit count differs')
        proposed=matrix(audit['proposed_delta'])@a['initial']
        fit_before=residual_stats(target-before,mask)
        fit_after=residual_stats(target-project(a['sx'][matches[:,0]],proposed),mask)
        check(math.isclose(fit_before['rmse_m'],audit['rmse_before_m'],abs_tol=TOL,rel_tol=1e-10),'Original fit RMSE before differs')
        check(math.isclose(fit_after['rmse_m'],audit['rmse_after_m'],abs_tol=TOL,rel_tol=1e-10),'Original fit RMSE after differs')
    else:
        check(not mask.any(),'Early return mislabeled as final inliers')
        proposed=a['initial']
    truth=a['evaluation_only_clean_transform']
    projected_true=project(a['sx'][matches[:,0]],truth)
    residual_true=target-projected_true
    residual_raw=a['receiver_raw_xy'][matches[:,1]]-projected_true
    residual_applied=target-project(a['sx'][matches[:,0]],a['actual_decoded_corrected_transform'])
    all_mask=np.ones(n,dtype=bool)
    geom=record['local_feature_geometry'];bounds=np.asarray(ctx['lidar_range'],dtype=float)
    shape=geom['feature_shape'];voxel=np.asarray(geom['voxel_size'],dtype=float)
    check(len(shape)==4 and bounds.shape==(6,),'Missing feature geometry')
    step=np.array([(bounds[3]-bounds[0])/shape[3],(bounds[4]-bounds[1])/shape[2]])
    grid_extent=np.array([geom['scatter_nx']*voxel[0],geom['scatter_ny']*voxel[1]])
    same(grid_extent,bounds[3:5]-bounds[:2],'Point range and scatter extent differ')
    for key in ('sx','tx'):
        check((a[key]>=bounds[:2]-TOL).all() and (a[key]<=bounds[3:5]+TOL).all(),'Anchors outside local range')
    # This is a conditional coordinate-convention diagnostic, not an applied
    # correction. A first3x3,pad1,stride2 conv has a different nominal sample
    # center than assigning each output cell its uniform full-range center.
    offset=.5*(voxel[:2]-step)
    relative_effect=(np.eye(2)-truth[:2,:2])@offset
    nearest=np.linalg.norm(project(a['sx'][matches[:,0]],truth)[:,None,:]-a['tx'][None,:,:],axis=2) if n else np.empty((0,len(a['tx'])))
    selected_length=np.linalg.norm(residual_true,axis=1)
    best_length=nearest.min(axis=1) if n else np.empty(0)
    nearest_gap=selected_length-best_length
    quantization=np.linalg.norm(a['receiver_raw_xy']-a['tx'],axis=1)
    analysis=dict(condition=ctx['condition'],frame=ctx['frame'],sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],
        accepted=audit['accepted'],reason=audit['reason'],matches=n,fit_inliers=int(mask.sum()),
        metric_before=row['metric_before'],metric_after=row['metric_after'],
        true_pose_residual_all_matches=residual_stats(residual_true,all_mask),
        true_pose_residual_fit_inliers=residual_stats(residual_true,mask),
        true_pose_raw_receiver_residual_fit_inliers=residual_stats(residual_raw,mask),
        applied_pose_residual_fit_inliers=residual_stats(residual_applied,mask),
        nearest_geometry=dict(selected_is_not_geometric_nearest=int((nearest_gap>TOL).sum()),
            fit_inlier_selected_not_geometric_nearest=int(((nearest_gap>TOL)&mask).sum()),
            median_selected_minus_nearest_m=float(np.median(nearest_gap)) if n else None),
        receiver_coordinate_quantization_max_m=float(quantization.max()) if len(quantization) else 0.,
        grid=dict(feature_cell_step_m=step.tolist(),voxel_size_m=voxel.tolist(),
            extent_consistent=True,conditional_uniform_to_stride_sample_offset_m=offset.tolist(),
            conditional_relative_effect_norm_m=float(np.linalg.norm(relative_effect)),
            scope='Offset assumes first3x3,pad1,strided convolution and treats receptive-field centers as geometric coordinates. Not a proven correct feature-coordinate convention and not applied to algorithm.'),
        final_fit_available=final_fit)
    points=[]
    for i,(source_index,target_index) in enumerate(matches):
        points.append(dict(condition=ctx['condition'],frame=ctx['frame'],sender_id=ctx['sender_id'],
            source_index=int(source_index),receiver_index=int(target_index),actual_fit_inlier=bool(mask[i]),
            source_x=float(a['sx'][source_index,0]),source_y=float(a['sx'][source_index,1]),
            receiver_x=float(target[i,0]),receiver_y=float(target[i,1]),
            clean_projected_source_x=float(projected_true[i,0]),clean_projected_source_y=float(projected_true[i,1]),
            true_pose_residual_dx=float(residual_true[i,0]),true_pose_residual_dy=float(residual_true[i,1]),
            true_pose_residual_norm=float(selected_length[i]),nearest_geometry_gap_m=float(nearest_gap[i])))
    return analysis,points


def analyze(source):
    source=Path(source).resolve();manifest=verify()
    capture=read(source/'capture_result.json');reference=read(CAPTURE/'reference.json')
    check(capture['status']=='ANCHOR_CORRESPONDENCE_CAPTURE_OK','Capture not accepted')
    check(capture['capture_release_sha256']==manifest,'Capture release differs')
    check(capture['original_reference_sha256']==reference['source_sha256'],'Old evidence reference differs')
    for name,expected in reference['source_sha256'].items():
        if name!='provenance.json':check(sha(source/name)==expected,'Original result/packet bytes differ: '+name)
    for name,expected in capture['capture_files_sha256'].items():
        check(sha(source/name)==expected,'Capture file hash differs: '+name)
    records=[json.loads(x) for x in (source/'capture_frames.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    rows=[json.loads(x) for x in (source/'frames.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    check(len(records)==len(rows)==capture['captured_agent_frames']==30,'Capture count differs')
    feature_id=read(source/'provenance.json')['feature_id']
    analyses=[];points=[]
    with ZipFile(source/'correspondences.zip') as archive:
        check(archive.testzip() is None,'Corrupt correspondence archive')
        expected_members=[r[key] for r in records for key in ('arrays_member','actual_correction_packet_member')]
        check(len(expected_members)==len(set(expected_members)) and set(archive.namelist())==set(expected_members),'Archive member set differs')
        import numpy as np
        for record,row in zip(records,rows):
            ctx=record['context']
            check(all(ctx[key]==row[key] for key in ('condition','frame','sender_id','receiver_id')),'Record route/order differs')
            check(all(record[key]==row[key] for key in ('registration','metric_before','metric_after')),'Record audit differs')
            feedback=(source/f"{ctx['condition']}_frame{ctx['frame']}_summary.bin").read_bytes()
            with np.load(BytesIO(archive.read(record['arrays_member'])),allow_pickle=False) as arrays:
                analysis,part=inspect_arrays(arrays,record,row,feedback,archive.read(record['actual_correction_packet_member']),feature_id)
            analyses.append(analysis);points.extend(part)
    groups=defaultdict(list)
    for item in analyses:groups[item['condition']].append(item)
    summary={}
    for name,items in groups.items():
        valid=[x for x in items if x['true_pose_residual_fit_inliers']['rmse_m'] is not None]
        summary[name]=dict(agent_frames=len(items),accepted=sum(x['accepted'] for x in items),
            median_true_pose_inlier_rmse_m=statistics.median(x['true_pose_residual_fit_inliers']['rmse_m'] for x in valid),
            median_true_pose_inlier_bias_vector_m=statistics.median(x['true_pose_residual_fit_inliers']['mean_vector_norm_m'] for x in valid),
            median_true_pose_inlier_directional_coherence=statistics.median(x['true_pose_residual_fit_inliers']['directional_coherence'] for x in valid),
            total_fit_inliers=sum(x['fit_inliers'] for x in items),
            fit_inliers_not_geometric_nearest=sum(x['nearest_geometry']['fit_inlier_selected_not_geometric_nearest'] for x in items),
            maximum_receiver_coordinate_quantization_m=max(x['receiver_coordinate_quantization_max_m'] for x in items),
            maximum_conditional_grid_offset_effect_m=max(x['grid']['conditional_relative_effect_norm_m'] for x in items))
    report=dict(status='ANCHOR_CORRESPONDENCE_ANALYSIS_OK',source=str(source),
        source_sha256={name:sha(source/name) for name in ('capture_result.json','capture_frames.jsonl','correspondences.zip','frames.jsonl','result.json')},
        numeric_recompute_absolute_tolerance=TOL,summary=summary,frames=analyses,
        scope='Offline true-pose residual diagnosis on saved original matches/refit inliers, not new registration/AP/training or gate selection. Geometric nearest is a proximity proxy, not a same-physical-object label. No static/dynamic ground truth attribution.')
    return report,points


def write_outputs(out,report,points):
    out.mkdir(parents=True,exist_ok=False)
    (out/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if points:
        with (out/'matched_points.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    lines=['实际匹配对应与坐标核验','', '已核对原输出字节、捕获档案哈希/CRC、原匹配索引、实际回传增量、拟合残差与真实位姿误差。',
        '仅做离线分析，不改算法/门限、不运行模型。真实位姿不用于推理决策。','']
    for name,row in report['summary'].items():
        lines += [name+f"：接受{row['accepted']}/{row['agent_frames']}。",
            f"  准确位姿下，原拟合内点RMSE中位数={row['median_true_pose_inlier_rmse_m']:.6f}米，残差均值向量长度中位数={row['median_true_pose_inlier_bias_vector_m']:.6f}米。",
            f"  原拟合内点中，所选接收锚点不是几何最近者：{row['fit_inliers_not_geometric_nearest']}/{row['total_fit_inliers']}。这不是错误物体匹配率。",
            f"  接收坐标量化最大位移={row['maximum_receiver_coordinate_quantization_m']:.6f}米；条件性网格中心偏移的相对影响上界（本组）={row['maximum_conditional_grid_offset_effect_m']:.6f}米。"]
    lines += ['', '解释限制：',
        '准确位姿下残差仍非零，可能来自不同物理位置的锚点、跨视角响应和局部质心漂移、时差或量化。单凭残差不能确定各项比例。',
        '原RANSAC内点针对拟合的估计定义，不保证是真实同物体对应；必须同时看全部匹配与拟合内点。',
        '条件性网格偏移只计算一种卷积采样中心约定的影响，不证明这是实际实现错误，也不修改坐标。',
        '量化位移小不能自动推出最终姿态估计受量化影响也小，退化几何可能放大扰动；本报告未做反事实重配准。',
        'CSV提供对应坐标与准确位姿投影，供进一步画图/检查。原始点云和物体标签未捕获，不能直接分静态/动态成因。']
    (out/'对应关系诊断结论.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    report,points=analyze(args.input_dir)
    out=args.output_dir or args.input_dir.parent/(args.input_dir.name+'_analysis')
    write_outputs(out,report,points)
    for name,row in report['summary'].items():
        print(name,'true_pose_inlier_RMSE_median:',round(row['median_true_pose_inlier_rmse_m'],6),
            'bias_vector_median:',round(row['median_true_pose_inlier_bias_vector_m'],6),
            'inliers_not_geometric_nearest:',row['fit_inliers_not_geometric_nearest'],'/',row['total_fit_inliers'])
    print(report['status'],out/'analysis.json')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
