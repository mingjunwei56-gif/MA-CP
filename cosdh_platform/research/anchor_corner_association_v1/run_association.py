"""Same corner pool, independent non-oracle matching, separate offline count audit."""
import argparse
from collections import Counter
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile
import numpy as np
from association import associate,offline_count_bound,SETTINGS

HERE=Path(__file__).resolve().parent;REFERENCE=HERE.parent/'anchor_corner_reference_v1';sys.path.insert(0,str(REFERENCE))
from run_corners import geometry,read,sha,load_run,verify_local_arrays,fixed_pair_register,encode_correction,decode_correction,matrix,_unpack,pose_error,outcome,ROLES,CONDITIONS,CLASSES
from corner_codec import encode,decode


def metric(values):
    values=list(values)
    return dict(n=len(values),mean=statistics.mean(values) if values else None,max=max(values) if values else None,
        at_least_six=sum(v>=6 for v in values),distribution=dict(sorted(Counter(values).items())))


def summary(records):
    groups={}
    for role in ROLES:
        for condition in CONDITIONS:
            selected=[r for r in records if r['metadata']['role']==role and r['condition']==condition]
            if not selected:continue
            modes={}
            for mode in ('identity','original','fixed_corner','independent_corner'):
                values=[r['modes'][mode] for r in selected];accepted=[v for v in values if v['accepted']];labels=Counter(v['outcome']['dominance'] for v in accepted)
                modes[mode]=dict(samples=len(values),accepted=len(accepted),accepted_labels={k:labels[k] for k in CLASSES[:-1]},mean_xy_m=statistics.mean(v['error']['xy_m'] for v in values),
                    mean_yaw_deg=statistics.mean(v['error']['yaw_deg'] for v in values),mean_application_bytes=statistics.mean(v['application_bytes'] for v in values),
                    pair_counts=metric(v['matches'] for v in values),reasons=dict(Counter(v['reason'] for v in values)))
            groups[role+'/'+condition]=modes
    clean=[r for r in records if r['condition']=='clean']
    capacity=dict(clean_agent_frames=len(clean),pool_minimum=metric(min(r['source_corners'],r['receiver_corners']) for r in clean),
        old_semantic_pair_filter=metric(r['modes']['fixed_corner']['matches'] for r in clean),estimated_independent_pairing=metric(r['modes']['independent_corner']['matches'] for r in clean),
        accurate_pose_compatible_count={str(t):metric(r['offline_count_bound'][str(t)] for r in clean) for t in SETTINGS['diagnostic_distances_m']})
    return groups,capacity


def analyze(reference_run,progress=False):
    reference_run=Path(reference_run).resolve();previous=read(reference_run/'result.json')
    if previous['status']!='GEOMETRIC_CORNER_REFERENCE_COMPLETED':raise ValueError('Wrong reference result')
    for n,h in previous['source_sha256'].items():
        if sha(REFERENCE/n)!=h:raise ValueError('Original corner source changed')
    root=Path(previous['input_capture']);capture=read(root/'result.json')
    if capture['status']!='ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED' or not capture['clean_noisy_geometry_bitwise'] or not capture['original_observables_labels_packets_bitwise']:raise ValueError('Unverified original capture')
    before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
    if before!=previous['input_sha256']:raise ValueError('Reference capture changed')
    previous_hashes={p.name:sha(p) for p in reference_run.iterdir() if p.is_file()}
    lookup,local=geometry(root,capture,progress)
    saved_local=[json.loads(s) for s in (reference_run/'local_candidates.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    if local!=saved_local:raise AssertionError('Recomputed local corner pool differs from saved experiment')
    saved_decisions={r['sample_id']:r for r in [json.loads(s) for s in (reference_run/'decisions.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]}
    rows,pilot,schema=load_run(root/'reproduced_pilot');records=[];graph_by_route={}
    with ZipFile(root/'reproduced_pilot/observations.zip') as obs,ZipFile(root/'reproduced_pilot/evaluation_only.zip') as ev:
        for row in rows:
            meta=row['metadata'];sid=row['sample_id'];prefix=(meta['official_source'],meta['scene_id'],meta['dataset_index'])
            source=lookup[prefix+(meta['sender_id'],)];target=lookup[prefix+(meta['receiver_id'],)]
            with np.load(BytesIO(obs.read(sid+'.npz')),allow_pickle=False) as a:old={k:a[k] for k in a.files}
            summary_packet=obs.read(sid+'_summary.bin');summary_meta,_=_unpack(summary_packet,b'AS01');verify_local_arrays(source,target,old,summary_packet,summary_meta)
            aux=encode(summary_packet,target['fine_xy'],target['valid'],'position');received,flags=decode(aux,summary_packet,'position',len(target['xy']))
            source_xy=source['fine_xy'][source['valid']];target_xy=received[flags]
            # Deployment-side decisions use estimated transform ONLY.
            independent=associate(source_xy,target_xy,old['initial'])
            selected=old['matches'][source['valid'][old['matches'][:,0]]&flags[old['matches'][:,1]]]
            sx_fixed=old['source_xy'].copy();tx_fixed=old['receiver_xy'].copy();sx_fixed[source['valid']]=source['fine_xy'][source['valid']];tx_fixed[flags]=received[flags]
            configs={
                'original':(old['source_xy'],old['source_desc'],old['receiver_xy'],old['receiver_desc'],old['matches'],b''),
                'fixed_corner':(sx_fixed,old['source_desc'],tx_fixed,old['receiver_desc'],selected,aux),
                'independent_corner':(source_xy,np.zeros((len(source_xy),16)),target_xy,np.zeros((len(target_xy),16)),independent,aux)}
            pending={}
            for mode,(sx,sd,tx,td,pairs,extension) in configs.items():
                audit=fixed_pair_register(sx,sd,tx,td,old['initial'],pairs,303+meta['dataset_index']);dependency=summary_packet+extension
                packet=encode_correction(audit['delta'],dependency,sender_id=meta['sender_id'],receiver_id=meta['receiver_id'],frame=meta['dataset_index'])
                delta=decode_correction(packet,dependency,sender_id=meta['sender_id'],receiver_id=meta['receiver_id'],frame=meta['dataset_index'])
                if mode=='original' and packet!=obs.read(sid+'_applied.bin'):raise AssertionError('Original packet not bitwise reproduced')
                pending[mode]=dict(audit=audit,transform=matrix(delta)@old['initial'],pairs=pairs.tolist(),application_bytes=len(summary_packet)+len(extension)+len(packet))
            if pending['fixed_corner']['application_bytes']!=pending['independent_corner']['application_bytes']:raise AssertionError('Association ablation changed byte budget')
            # Offline truth is read only after association/registration decisions.
            with np.load(BytesIO(ev.read(sid+'.npz')),allow_pickle=False) as a:truth=a['clean_transform'].copy()
            bounds=offline_count_bound(source_xy,target_xy,truth);route=prefix+(meta['sender_id'],meta['receiver_id'])
            if route in graph_by_route and graph_by_route[route]!=bounds:raise AssertionError('Same geometry has different diagnostic capacity')
            graph_by_route[route]=bounds;before_error=pose_error(old['initial'],truth);modes={}
            for mode,v in pending.items():
                error=pose_error(v['transform'],truth);modes[mode]=dict(accepted=v['audit']['accepted'],reason=v['audit']['reason'],matches=len(v['pairs']),pairs=v['pairs'],
                    error=error,outcome=outcome(before_error,error),application_bytes=v['application_bytes'])
            prior=saved_decisions[sid]['modes']['corner_position'];now=modes['fixed_corner']
            if prior['accepted']!=now['accepted'] or prior['used_pairs']!=now['pairs'] or any(abs(prior['error'][k]-now['error'][k])>1e-10 for k in ('xy_m','yaw_deg')):raise AssertionError('Previous fixed-corner result not reproduced')
            identity=encode_correction([0,0,0],summary_packet,sender_id=meta['sender_id'],receiver_id=meta['receiver_id'],frame=meta['dataset_index'])
            modes['identity']=dict(accepted=False,reason='identity_reference',matches=0,error=before_error,outcome=outcome(before_error,before_error),application_bytes=len(summary_packet)+len(identity))
            records.append(dict(sample_id=sid,metadata=meta,condition=row['condition'],source_corners=len(source_xy),receiver_corners=len(target_xy),offline_count_bound=bounds,modes=modes))
    if before!={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()} or previous_hashes!={p.name:sha(p) for p in reference_run.iterdir() if p.is_file()}:raise AssertionError('Previous evidence changed')
    groups,capacity=summary(records)
    return dict(status='INDEPENDENT_CORNER_ASSOCIATION_COMPLETED',samples=len(records),original_bitwise_verified_samples=len(records),previous_fixed_corner_verified_samples=len(records),
        recomputed_valid_corners=sum(r['valid_after_dedup'] for r in local),groups=groups,capacity=capacity,settings=SETTINGS,original_input_sha256=before,reference_run_sha256=previous_hashes,
        training=False,AP_evaluated=False,
        scope='Same physical-corner candidate pool, estimated-pose-only association; no new detector, descriptor, threshold sweep or RANSAC changes. Offline accurate-pose graph maximum cardinality is an optimistic compatible-count bound at declared distance, NOT physical correspondence labels, deployable association, calibrated probability or AP bound. Six-pair capacity is necessary under the fixed rule, not sufficient for spread/robustness or successful pose correction.'),records


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-run',type=Path,required=True);p.add_argument('--output-dir',type=Path);args=p.parse_args()
    manifest=read(HERE/'manifest.json')
    for n,h in manifest.items():
        if sha(HERE/n)!=h:raise ValueError('Association source differs: '+n)
    ref=args.reference_run.resolve();out=(args.output_dir or HERE/'runs'/('fixed_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists():raise FileExistsError(out)
    if out==ref or ref in out.parents:raise ValueError('Output must be outside reference evidence')
    r,records=analyze(ref,True);r.update(source_sha256=manifest,reference_run=str(ref));out.mkdir(parents=True,exist_ok=False)
    (out/'result.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (out/'decisions.jsonl').open('x',encoding='utf-8') as f:
        for row in records:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    lines=['同一696个交点候选的独立关联对照：无新候选、无训练、原配准要求不变。','']
    for g,modes in r['groups'].items():
        for mode,v in modes.items():lines.append(f"{g}/{mode}: accepted={v['accepted']}/{v['samples']} pairs={v['pair_counts']} xy={v['mean_xy_m']:.6f} yaw={v['mean_yaw_deg']:.6f} bytes={v['mean_application_bytes']:.1f} labels={v['accepted_labels']}")
        print(g,'independent accepted:',modes['independent_corner']['accepted'],'XY/yaw:',modes['independent_corner']['mean_xy_m'],modes['independent_corner']['mean_yaw_deg'])
    lines+=['',json.dumps(r['capacity'],ensure_ascii=False,indent=2),'',r['scope']];(out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Capacity:',json.dumps(r['capacity'],ensure_ascii=False));print(r['status'],'samples:',r['samples'],'full_result:',out/'result.json')


if __name__=='__main__':main()
