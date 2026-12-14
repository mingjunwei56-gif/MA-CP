"""Clean-reference patch overlap vs BEV anchor disagreement, no new method/AP."""
import argparse
from collections import defaultdict
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
SHAPE=HERE.parent/'anchor_geometry_patch_v1/analysis_v1'
sys.path.insert(0,str(SHAPE))
from run_shape_analysis import load_run, read, sha, validate_patch, array_digest, ROLES
import registration
from geometry_metrics import RADII_M,DISTANCES_M,neighborhood,transform_xyz,overlap


def dist(values):
    values=list(values)
    return dict(n=len(values),mean=statistics.mean(values) if values else None,p50=statistics.median(values) if values else None,
        p90=float(np.quantile(values,.9)) if values else None)


def stratum(d):return 'under_0.2' if d<.2 else '0.2_to_0.4' if d<.4 else '0.4_to_0.8' if d<.8 else 'over_0.8'


def original_consensus(old,seed):
    captured={};previous=sys.getprofile();code=registration.register.__code__
    def observe(frame,event,value):
        if event=='return' and frame.f_code is code:
            audit=value[1];captured['matches']=frame.f_locals['matches'].copy();captured['audit']=audit
            captured['mask']=frame.f_locals['best'].copy() if 'proposed_delta' in audit else None
    try:
        sys.setprofile(observe)
        registration.register(old['source_xy'],old['source_desc'],old['receiver_xy'],old['receiver_desc'],old['initial'],seed=seed)
    finally:sys.setprofile(previous)
    if not np.array_equal(captured['matches'],old['matches']):raise AssertionError('Original matched pairs differ during consensus replay')
    mask=captured['mask']
    if mask is not None and (mask.shape!=(len(old['matches']),) or int(mask.sum())!=captured['audit']['inliers']):raise AssertionError('Original consensus count differs')
    return captured['audit'],mask


def summarize(pairs):
    result={}
    for radius in RADII_M:
        rows=[p['radii'][str(radius)] for p in pairs];valid=[r for r in rows if r['available']]
        frame_means=defaultdict(list)
        for p in pairs:
            r=p['radii'][str(radius)]
            if r['available']:frame_means[p['sample_id']].append(r['symmetric_coverage']['0.4'])
        pca=[r[side] for r in rows for side in ('source_pca','receiver_pca') if r[side]['available']]
        result[str(radius)]=dict(pairs=len(rows),both_nonempty=len(valid),either_empty=len(rows)-len(valid),
            source_point_count=dist(r['source_points'] for r in rows),receiver_point_count=dist(r['receiver_points'] for r in rows),
            pair_weighted_symmetric_coverage={str(t):dist(r['symmetric_coverage'][str(t)] for r in valid) for t in DISTANCES_M},
            agent_frame_weighted_coverage_at_0_4=dist(statistics.mean(v) for v in frame_means.values()),
            directional_p50_distance_m=dist(r[side]['p50_m'] for r in valid for side in ('source_to_receiver','receiver_to_source')),
            pca_patches=len(pca),pca_abs_normal_z=dist(r['abs_normal_z'] for r in pca),
            pca_smallest_to_middle_ratio=dist(r['smallest_to_middle_eigenvalue_ratio'] for r in pca),
            pca_horizontal_normal_energy=dist(r['horizontal_normal_energy'] for r in pca))
    return dict(pairs=len(pairs),bev_pair_distance_m=dist(p['bev_pair_distance_m'] for p in pairs),radii=result)


def analyze(root,progress=False):
    root=Path(root).resolve();capture=read(root/'result.json')
    if capture['status']!='ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED' or not capture['clean_noisy_geometry_bitwise'] or not capture['original_observables_labels_packets_bitwise']:raise ValueError('Unverified capture')
    for name,value in capture['files_sha256'].items():
        if sha(root/name)!=value:raise ValueError('Geometry file hash differs')
    fingerprint={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
    rows,pilot,schema=load_run(root/'reproduced_pilot');rows=[r for r in rows if r['condition']=='clean']
    index=[json.loads(s) for s in (root/'geometry_index.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    lookup={};arrays={}
    with ZipFile(root/'geometry_patches.zip') as z:
        if len(z.namelist())!=len(index) or set(z.namelist())!={r['record_id']+'.npz' for r in index}:raise ValueError('Geometry index/archive differs')
        for r in index:
            m=r['metadata'];key=(m['official_source'],m['scene_id'],m['dataset_index'],m['agent_id'])
            if key in lookup:raise ValueError('Duplicate agent geometry')
            with np.load(BytesIO(z.read(r['record_id']+'.npz')),allow_pickle=False) as a:patch={k:a[k] for k in a.files}
            if array_digest(patch)!=r['arrays_sha256']:raise ValueError('Geometry array hash differs')
            validate_patch(patch);lookup[key]=r['record_id'];arrays[r['record_id']]=patch
    pairs=[];frame_records=[];cache={}
    with ZipFile(root/'reproduced_pilot/observations.zip') as obs,ZipFile(root/'reproduced_pilot/evaluation_only.zip') as ev:
        for number,row in enumerate(rows,1):
            m=row['metadata'];prefix=(m['official_source'],m['scene_id'],m['dataset_index'])
            source_id=lookup[prefix+(m['sender_id'],)];target_id=lookup[prefix+(m['receiver_id'],)]
            source,target=arrays[source_id],arrays[target_id]
            with np.load(BytesIO(obs.read(row['sample_id']+'.npz')),allow_pickle=False) as a:old={k:a[k] for k in a.files}
            with np.load(BytesIO(ev.read(row['sample_id']+'.npz')),allow_pickle=False) as a:truth=a['clean_transform'].copy()
            if not np.array_equal(old['initial'],truth):raise AssertionError('Clean reference is not exact initial pose')
            if not np.array_equal(source['anchor_xy'][source['supported_indices']],old['source_xy']):raise AssertionError('Source anchor order differs')
            if not np.allclose(np.rint(target['anchor_xy'][target['supported_indices']]/.01)*.01,old['receiver_xy'],atol=1e-13,rtol=0):raise AssertionError('Receiver anchor order differs')
            audit,consensus=original_consensus(old,303+m['dataset_index'])
            if audit['accepted']!=bool(row['features']['original_gate_accepted']):raise AssertionError('Original acceptance replay differs')
            if audit['inliers']!=row['features']['inliers']:raise AssertionError('Original stored inlier count differs')
            frame_records.append(dict(sample_id=row['sample_id'],metadata=m,original_accepted=bool(row['features']['original_gate_accepted']),matches=len(old['matches'])))
            for pair_number,(si,ti) in enumerate(old['matches']):
                source_center=old['source_xy'][si]@truth[:2,:2].T+truth[:2,3];d=float(np.linalg.norm(source_center-old['receiver_xy'][ti]))
                record=dict(sample_id=row['sample_id'],metadata=m,pair_number=pair_number,source_supported_index=int(si),receiver_supported_index=int(ti),
                    original_accepted=bool(row['features']['original_gate_accepted']),in_original_refit_consensus=bool(consensus[pair_number]) if consensus is not None else None,
                    bev_pair_distance_m=d,bev_distance_stratum=stratum(d),radii={})
                for radius in RADII_M:
                    def points(rid,node):
                        key=(rid,int(node),radius)
                        if key not in cache:cache[key]=neighborhood(arrays[rid],int(node),radius)
                        return cache[key]
                    a=transform_xyz(points(source_id,si),truth);b=points(target_id,ti)
                    record['radii'][str(radius)]=overlap(a,b)
                pairs.append(record)
            if progress and number%10==0:print('Repeatability audit:',number,'/',len(rows),'matched_pairs:',len(pairs),flush=True)
    if fingerprint!={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}:raise AssertionError('Input evidence changed')
    return dict(status='ANCHOR_REPEATABILITY_AUDIT_COMPLETED',clean_agent_frames=len(rows),matched_pairs=len(pairs),overall=summarize(pairs),
        refit_consensus=summarize([p for p in pairs if p['in_original_refit_consensus']]),
        accepted_consensus=summarize([p for p in pairs if p['in_original_refit_consensus'] and p['original_accepted']]),
        accepted_consensus_by_role={role:summarize([p for p in pairs if p['metadata']['role']==role and p['in_original_refit_consensus'] and p['original_accepted']]) for role in ROLES},
        by_role={role:summarize([p for p in pairs if p['metadata']['role']==role]) for role in ROLES},
        by_scene={s:summarize([p for p in pairs if p['metadata']['scene_id']==s]) for s in sorted({r['metadata']['scene_id'] for r in rows})},
        by_bev_distance={b:summarize([p for p in pairs if p['bev_distance_stratum']==b]) for b in ('under_0.2','0.2_to_0.4','0.4_to_0.8','over_0.8')},
        original_accepted_frames=sum(r['original_accepted'] for r in frame_records),input_sha256=fingerprint,
        settings=dict(radii_m=RADII_M,nn_distances_m=DISTANCES_M,pca_min_points=6,nearest_neighbor_block=128,downsampling=False,consensus='observe original register best mask, no GT used for consensus'),
        training=False,new_matching=False,new_registration=False,AP_evaluated=False,
        scope='Offline truth-aligned overlap diagnosis ONLY, not a deployable method, oracle AP or true physical-correspondence accuracy. Clean frames only avoid counting duplicated noisy views. Large overlapping patches may share background despite different anchors. PCA normal is a coarse descriptive direction, not a calibrated observability bound. Equal-pair and agent-frame summaries are dependent exploratory observations; no hypothesis testing or gate selection.'),pairs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-capture',type=Path,required=True);p.add_argument('--output-dir',type=Path);args=p.parse_args()
    manifest=read(HERE/'manifest.json')
    for name,h in manifest.items():
        if sha(HERE/name)!=h:raise ValueError('Audit source changed: '+name)
    root=args.input_capture.resolve();out=(args.output_dir or HERE/'runs'/('audit_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists():raise FileExistsError(out)
    if out==root or root in out.parents:raise ValueError('Output must be outside original evidence')
    result,pairs=analyze(root,True);result['input_capture']=str(root);result['source_sha256']=manifest
    out.mkdir(parents=True,exist_ok=False)
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (out/'pair_diagnostics.jsonl').open('x',encoding='utf-8') as f:
        for row in pairs:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    print(result['status'],'clean_frames:',result['clean_agent_frames'],'pairs:',result['matched_pairs'])
    print('BEV_pair_distance:',result['overall']['bev_pair_distance_m'])
    print('accepted_consensus_pairs:',result['accepted_consensus']['pairs'],'BEV_distance:',result['accepted_consensus']['bev_pair_distance_m'])
    for radius,r in result['overall']['radii'].items():
        print('radius_m:',radius,'both_nonempty:',r['both_nonempty'],'symmetric_coverage_at_0.4:',r['pair_weighted_symmetric_coverage']['0.4']['mean'],
            'pca_patches:',r['pca_patches'],'mean_abs_normal_z:',r['pca_abs_normal_z']['mean'])
    print('full_result:',out/'result.json')


if __name__=='__main__':main()
