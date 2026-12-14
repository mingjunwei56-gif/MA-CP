"""Fixed-pair geometry-intersection coordinate ablation; local CPU only."""
import argparse
from collections import Counter
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import sys
from types import FunctionType
from zipfile import ZipFile,ZIP_STORED
import numpy as np
from corners import estimate,deduplicate,SETTINGS
from corner_codec import encode,decode

HERE=Path(__file__).resolve().parent;SHAPE=HERE.parent/'anchor_geometry_patch_v1/analysis_v1'
sys.path.insert(0,str(SHAPE))
from run_shape_analysis import read,sha,load_run,validate_patch,array_digest,verify_local_arrays,pose_error,outcome,encode_correction,decode_correction,matrix,_unpack,ROLES,CONDITIONS,CLASSES
import registration


def fixed_pair_register(sx,sd,tx,td,initial,pairs,seed):
    namespace=dict(registration.register.__globals__);namespace['mutual_matches']=lambda *unused:pairs.copy()
    function=FunctionType(registration.register.__code__,namespace,'fixed_pair_register');function.__kwdefaults__=registration.register.__kwdefaults__
    return function(sx,sd,tx,td,initial,seed=seed)[1]


def geometry(root,capture,progress=False):
    for n,h in capture['files_sha256'].items():
        if sha(root/n)!=h:raise ValueError('Geometry input hash mismatch')
    index=[json.loads(s) for s in (root/'geometry_index.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    lookup={};details=[]
    with ZipFile(root/'geometry_patches.zip') as archive:
        if set(archive.namelist())!={r['record_id']+'.npz' for r in index}:raise ValueError('Geometry archive/index differs')
        for number,record in enumerate(index,1):
            with np.load(BytesIO(archive.read(record['record_id']+'.npz')),allow_pickle=False) as a:patch={k:a[k] for k in a.files}
            if array_digest(patch)!=record['arrays_sha256']:raise ValueError('Geometry array bits differ')
            validate_patch(patch);candidates=[]
            for slot,base in enumerate(patch['supported_indices']):
                a,b=patch['patch_indptr'][base:base+2];points=patch['xyz'][patch['patch_indices'][a:b]]
                seed=int(np.random.SeedSequence([303,slot]).generate_state(1)[0])
                candidates.append(estimate(points,patch['anchor_xy'][base],seed))
            valid=deduplicate(candidates);xy=np.zeros((len(valid),2))
            for i,c in enumerate(candidates):
                c['selected_after_dedup']=bool(valid[i])
                if valid[i]:xy[i]=c['xy']
                elif c['valid']:c['reason']='duplicate_corner'
            meta=record['metadata'];key=(meta['official_source'],meta['scene_id'],meta['dataset_index'],meta['agent_id'])
            if key in lookup:raise ValueError('Duplicate local geometry')
            keep=patch['supported_indices'];lookup[key]=dict(xy=patch['anchor_xy'][keep].copy(),desc=patch['semantic_descriptors'][keep].copy(),fine_xy=xy,valid=valid)
            details.append(dict(record_id=record['record_id'],metadata=meta,anchors=len(valid),valid_after_dedup=int(valid.sum()),candidates=candidates))
            if progress and number%10==0:print('Local corner extraction:',number,'/',len(index),'valid:',sum(r['valid_after_dedup'] for r in details),flush=True)
    return lookup,details


def summarize(records):
    import statistics
    groups={}
    for role in ROLES:
        for condition in CONDITIONS:
            rows=[r for r in records if r['metadata']['role']==role and r['condition']==condition];modes={}
            if not rows:continue
            for mode in ('identity','original','corner_support','corner_position'):
                values=[r['modes'][mode] for r in rows];accepted=[v for v in values if v['accepted']];labels=Counter(v['outcome']['dominance'] for v in accepted)
                modes[mode]=dict(samples=len(rows),accepted=len(accepted),accepted_labels={k:labels[k] for k in CLASSES[:-1]},mean_xy_m=statistics.mean(v['error']['xy_m'] for v in values),
                    mean_yaw_deg=statistics.mean(v['error']['yaw_deg'] for v in values),mean_pairs=statistics.mean(v['matches'] for v in values),
                    mean_application_bytes=statistics.mean(v['application_bytes'] for v in values),
                    scene_mean_errors={s:{k:statistics.mean(r['modes'][mode]['error'][k] for r in rows if r['metadata']['scene_id']==s) for k in ('xy_m','yaw_deg')} for s in sorted({r['metadata']['scene_id'] for r in rows})})
            groups[role+'/'+condition]=modes
    return groups


def analyze(root,progress=False):
    root=Path(root).resolve();capture=read(root/'result.json')
    if capture['status']!='ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED' or not capture['clean_noisy_geometry_bitwise'] or not capture['original_observables_labels_packets_bitwise']:raise ValueError('Unverified capture')
    before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
    lookup,local=geometry(root,capture,progress);rows,pilot,schema=load_run(root/'reproduced_pilot');records=[]
    with ZipFile(root/'reproduced_pilot/observations.zip') as obs,ZipFile(root/'reproduced_pilot/evaluation_only.zip') as ev:
        for row in rows:
            meta=row['metadata'];sid=row['sample_id'];prefix=(meta['official_source'],meta['scene_id'],meta['dataset_index'])
            source=lookup[prefix+(meta['sender_id'],)];target=lookup[prefix+(meta['receiver_id'],)]
            with np.load(BytesIO(obs.read(sid+'.npz')),allow_pickle=False) as a:old={k:a[k] for k in a.files}
            summary=obs.read(sid+'_summary.bin');summary_meta,_=_unpack(summary,b'AS01');verify_local_arrays(source,target,old,summary,summary_meta)
            pairs=old['matches'];selected=pairs[source['valid'][pairs[:,0]]&target['valid'][pairs[:,1]]]
            pending={}
            for mode in ('original','corner_support','corner_position'):
                sx,tx=old['source_xy'].copy(),old['receiver_xy'].copy();aux=b'';used=pairs
                if mode!='original':
                    kind='support' if mode=='corner_support' else 'position';aux=encode(summary,target['fine_xy'],target['valid'],kind)
                    received,flags=decode(aux,summary,kind,len(tx))
                    if not np.array_equal(flags,target['valid']):raise AssertionError('Decoded support differs')
                    used=selected
                    if mode=='corner_position':sx[source['valid']]=source['fine_xy'][source['valid']];tx[flags]=received[flags]
                audit=fixed_pair_register(sx,old['source_desc'],tx,old['receiver_desc'],old['initial'],used,303+meta['dataset_index'])
                dependency=summary+aux;packet=encode_correction(audit['delta'],dependency,sender_id=meta['sender_id'],receiver_id=meta['receiver_id'],frame=meta['dataset_index'])
                delta=decode_correction(packet,dependency,sender_id=meta['sender_id'],receiver_id=meta['receiver_id'],frame=meta['dataset_index'])
                if mode=='original' and packet!=obs.read(sid+'_applied.bin'):raise AssertionError('Original correction packet not bitwise reproduced')
                pending[mode]=dict(audit=audit,transform=matrix(delta)@old['initial'],matches=len(used),aux_bytes=len(aux),application_bytes=len(summary)+len(aux)+len(packet),used_pairs=used.tolist())
            with np.load(BytesIO(ev.read(sid+'.npz')),allow_pickle=False) as a:truth=a['clean_transform'].copy()
            initial_error=pose_error(old['initial'],truth);modes={}
            for mode,v in pending.items():
                error=pose_error(v['transform'],truth)
                modes[mode]=dict(accepted=v['audit']['accepted'],reason=v['audit']['reason'],matches=v['matches'],inliers=v['audit']['inliers'],used_pairs=v['used_pairs'],
                    error=error,outcome=outcome(initial_error,error),aux_bytes=v['aux_bytes'],application_bytes=v['application_bytes'])
            if modes['corner_support']['used_pairs']!=modes['corner_position']['used_pairs']:raise AssertionError('Coordinate control used different pair identities')
            identity=encode_correction([0,0,0],summary,sender_id=meta['sender_id'],receiver_id=meta['receiver_id'],frame=meta['dataset_index'])
            modes['identity']=dict(accepted=False,matches=0,error=initial_error,outcome=outcome(initial_error,initial_error),application_bytes=len(summary)+len(identity))
            records.append(dict(sample_id=sid,metadata=meta,condition=row['condition'],modes=modes))
    if before!={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}:raise AssertionError('Original evidence changed')
    reasons=Counter(c['reason'] for r in local for c in r['candidates'])
    result=dict(status='GEOMETRIC_CORNER_REFERENCE_COMPLETED',samples=len(records),local_agent_frames=len(local),original_bitwise_verified_samples=len(records),
        local_supported_anchors=sum(r['anchors'] for r in local),valid_corners=sum(r['valid_after_dedup'] for r in local),candidate_reasons=dict(reasons),groups=summarize(records),
        settings=SETTINGS,input_sha256=before,training=False,AP_evaluated=False,
        scope='Fixed engineering geometry reference on explored scenes, not a validated novel method. Frozen original semantic pairs; same subset for coordinate control, no GT in extraction or registration. Static settings preprovisioned; unicast application bytes include original summary+corner flags/sparse coordinates+correction only, not full system cost. Condition number/fit residual are uncalibrated diagnostics, not location covariance or correspondence probability. Sparse fallback is not proof of good registration.')
    return result,local,records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-capture',type=Path,required=True);parser.add_argument('--output-dir',type=Path);args=parser.parse_args()
    manifest=read(HERE/'manifest.json')
    for n,h in manifest.items():
        if sha(HERE/n)!=h:raise ValueError('Corner reference source changed: '+n)
    root=args.input_capture.resolve();out=(args.output_dir or HERE/'runs'/('fixed_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists():raise FileExistsError(out)
    if out==root or root in out.parents:raise ValueError('Output must be outside original evidence')
    result,local,records=analyze(root,True);result.update(source_sha256=manifest,input_capture=str(root))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (('local_candidates.jsonl',local),('decisions.jsonl',records)):
        with (out/name).open('x',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=['固定双竖直面交点精细锚点参考：原语义点对不变，位置对照使用完全相同有效子集，无训练、无AP。','']
    for group,modes in result['groups'].items():
        for mode,v in modes.items():lines.append(f"{group}/{mode}: accepted={v['accepted']}/{v['samples']} xy={v['mean_xy_m']:.6f} yaw={v['mean_yaw_deg']:.6f} pairs={v['mean_pairs']:.2f} bytes={v['mean_application_bytes']:.1f} labels={v['accepted_labels']}")
        print(group,'XY original/support/fine:',*(round(modes[k]['mean_xy_m'],6) for k in ('original','corner_support','corner_position')),'fine_accepted:',modes['corner_position']['accepted'])
    lines+=['',result['scope']];(out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(result['status'],'samples:',result['samples'],'valid_corners:',result['valid_corners'],'/',result['local_supported_anchors'])
    print('full_result:',out/'result.json')


if __name__=='__main__':main()
