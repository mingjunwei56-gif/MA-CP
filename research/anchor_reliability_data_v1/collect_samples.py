"""Small scene-disjoint reliability DATA pilot; frozen detector, no learning/AP."""
import argparse
from collections import Counter
import copy
from datetime import datetime
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from zipfile import ZipFile,ZIP_STORED

from sampling import make_plan
from data_release import HERE,ROOT,verify,sha


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def reference_api():
    from types import SimpleNamespace
    research=HERE.parent;pilot=research/'anchor_summary_v1';experiment=ROOT/'cosdh_platform/experiments'
    # Bind the original pilot's release module BEFORE diagnostic_dataset adds
    # its joint-reference directory to sys.path (it has another release.py).
    sys.path.insert(0,str(pilot))
    import run_geometry as original_pilot
    if original_pilot.HERE!=pilot or original_pilot.ROOT!=ROOT:raise RuntimeError('Wrong original pilot/release module')
    import anchors
    import registration
    sys.path.insert(0,str(experiment/'selection_alignment_diagnostic_v1'))
    from diagnostic_dataset import DiagnosticDataset
    from joint_dataset import tree_hash
    sys.path.insert(0,str(research/'anchor_position_v1'))
    import positions
    import sample_schema
    return SimpleNamespace(pilot=original_pilot,anchors=anchors,registration=registration,
        DiagnosticDataset=DiagnosticDataset,tree_hash=tree_hash,positions=positions,schema=sample_schema)


def sample_identifier(metadata,condition):
    return hashlib.sha256(json.dumps([metadata,condition],sort_keys=True).encode()).hexdigest()[:24]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=('plan','collect'),default='plan')
    parser.add_argument('--dataset-root',type=Path,default=ROOT/'CoSDH-main/dataset/OPV2V')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.task=='collect' and os.environ.get('PYTHONHASHSEED')!='0':
        os.execve(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED='0'))
    release=verify();plan=make_plan(args.dataset_root)
    if args.task=='plan':
        out=args.output_dir or HERE/'runs'/('plan_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
        out.mkdir(parents=True,exist_ok=False);save(out/'plan.json',plan)
        print('RELIABILITY_SCENE_PLAN_OK base_frames:',plan['base_frames'],'observation_passes:',plan['observation_passes'])
        print('roles:',plan['selected_scenes']);print('official_test_sampled: False; module holdout is NOT unseen to frozen backbone');print('plan:',out/'plan.json')
        return
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7');os.environ['MPLBACKEND']='Agg'
    import numpy as np
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Reliability collection requires server CUDA; no model/output created')
    from torch.utils.data import DataLoader,Subset
    experiment=ROOT/'cosdh_platform/experiments';api=reference_api()
    DiagnosticDataset,tree_hash,extract=api.DiagnosticDataset,api.tree_hash,api.pilot.extract
    propose,encode_summary,decode_summary=api.anchors.propose,api.anchors.encode_summary,api.anchors.decode_summary
    encode_correction,decode_correction=api.anchors.encode_correction,api.anchors.decode_correction
    register,matrix=api.registration.register,api.registration.matrix
    representatives,ground=api.positions.representatives,api.positions.ground
    observable_features,offline_labels=api.schema.observable_features,api.schema.offline_labels
    import importlib.util
    spec=importlib.util.spec_from_file_location('_reliability_base_release',experiment/'joint_spatiotemporal_v1/release.py')
    baseline_release=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline_release)
    upstream=ROOT/'CoSDH-main';model_dir=upstream/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    baseline=baseline_release.check_baseline(model_dir);original_sources=baseline_release.source_hashes(upstream)
    sys.path.insert(0,str(upstream))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils
    from opencood.data_utils.datasets import build_dataset
    cfg=load_yaml(None,argparse.Namespace(model_dir=str(model_dir)))
    if cfg.get('noise_setting',{}).get('add_noise',False) or 'box_align' in cfg:raise ValueError('Disable original noise/correction')
    if cfg['train_params']['max_cav']!=plan['settings']['max_cav']:raise ValueError('Plan/model max_cav differs')
    cfg['fusion']['core_method']='intermediatelate'
    model=train_utils.create_model(cfg);state=torch.load(model_dir/'net_epoch26.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True);model.cuda().eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    bounds=cfg['model']['args']['lidar_range']
    feature_id='cosdh26:'+sha(model_dir/'net_epoch26.pth')+':scale0:group16-pool3-centroid-v1:pos-ctrl'
    out=args.output_dir or HERE/'runs'/('pilot_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out=out.resolve();out.mkdir(parents=True,exist_ok=False);save(out/'plan.json',plan)
    save(out/'provenance.json',dict(release_sha256=release,baseline=baseline,original_source_sha256=original_sources,feature_id=feature_id,
        injection=dict(master_seed=303,conditions=['clean','pose_mixture'],mixture_std_xy_m=[.05,.5],mixture_std_yaw_deg=[.1,1.],age_frames=0,
            scope='Controlled per-frame Gaussian scale mixture, not device calibration or temporal drift. Scales/error draws excluded from observable features.'),
        training=False,AP_evaluated=False))
    counts=Counter();labels_count=Counter();missing=Counter();seen_ids=set();paired_inputs={};feature_names=None
    with (
        (out/'observables.jsonl').open('x',encoding='utf-8') as observations,
        (out/'labels.jsonl').open('x',encoding='utf-8') as labels,
        ZipFile(out/'observations.zip','x',compression=ZIP_STORED) as arrays_zip,
        ZipFile(out/'evaluation_only.zip','x',compression=ZIP_STORED) as evaluation_zip,
        torch.no_grad()
    ):
        for role in ('fit','calibration','module_holdout'):
            chosen=sorted([s for s in plan['samples'] if s['role']==role],key=lambda s:s['dataset_index'])
            source=chosen[0]['official_source'];namespace={'train':0,'validate':1}[source]
            indices=[s['dataset_index'] for s in chosen]
            for condition in plan['conditions']:
                random.seed(303);np.random.seed(303);torch.manual_seed(303);torch.cuda.manual_seed_all(303)
                torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
                params=copy.deepcopy(cfg);params['validate_dir']=plan['inventories'][source]['root']
                base=build_dataset(params,visualize=False,train=False)
                inventory=plan['inventories'][source]
                if list(base.len_record)!=[s['end_index'] for s in inventory['scenes']] or [Path(p).name for p in base.scenario_folders]!=[s['scene_id'] for s in inventory['scenes']]:
                    raise AssertionError('Dataset indices/scenes differ from filename manifest')
                scene_lookup={s['scene_id']:i for i,s in enumerate(inventory['scenes'])}
                for item in chosen:
                    key=base.return_timestamp_key(base.scenario_database[scene_lookup[item['scene_id']]],item['scene_position'])
                    if key!=item['timestamp_key']:raise AssertionError('Dataset timestamp differs from plan')
                noise_seed=int(np.random.SeedSequence([303,namespace,23]).generate_state(1)[0])
                dataset=DiagnosticDataset(base,dict(age_frames=0,xy_std_m_per_axis=0.,yaw_std_deg=0.,seed=noise_seed))
                class VariableNoise:
                    def __len__(self):return len(dataset)
                    def __getitem__(self,index):
                        rng=np.random.default_rng(np.random.SeedSequence([303,namespace,index,19]))
                        self.scales=(0.,0.) if condition=='clean' else (float(rng.uniform(.05,.5)),float(rng.uniform(.1,1.)))
                        dataset.pose.position_std,dataset.pose.yaw_std=self.scales
                        return dataset[index]
                variable=VariableNoise()
                loader=DataLoader(Subset(variable,indices),batch_size=1,num_workers=0,shuffle=False,collate_fn=dataset.collate_batch_test)
                for position,raw in enumerate(loader):
                    if raw is None:raise ValueError('Invalid planned frame')
                    item=chosen[position];index=item['dataset_index']
                    key=(role,index);fingerprint=dataset.audit[-1]['fixed_inputs_sha256']
                    if condition=='clean':paired_inputs[key]=fingerprint
                    elif paired_inputs[key]!=fingerprint:raise AssertionError('Clean/mixture changed local data or selected links')
                    batch=train_utils.to_device(raw,torch.device('cuda'));before_hash=tree_hash(batch);ego=batch['ego']
                    ids=list(ego['cav_id_list']);n=int(ego['record_len'][0])
                    if str(ids[0])!=item['reference_ego']:raise AssertionError('Planned ego ordering differs')
                    vox=ego['processed_lidar'];vf,vn,vc=(vox[k].detach().cpu().numpy().copy() for k in ('voxel_features','voxel_num_points','voxel_coords'))
                    features=extract(model,batch);local=[]
                    if features.shape[0]!=n or len(ids)!=n:raise AssertionError('Local feature/agent ordering differs')
                    for agent in range(n):
                        xy,desc=propose(features[agent],bounds)
                        points,rows,slots=representatives(vf,vn,vc,agent,model.voxel_size,bounds)
                        supported=ground(xy,desc,points,rows,slots)
                        local.append((supported['original_xy'],supported['descriptors']))
                    feedback=encode_summary(*local[0],receiver_id=ids[0],frame=index,time_ms=index*100.,feature_id=feature_id)
                    _,target_xy,target_desc=decode_summary(feedback,receiver_id=ids[0],frame=index,feature_id=feature_id)
                    pair=ego['pairwise_t_matrix'][0].detach().cpu().numpy()
                    counts[(role,condition,'base_frames')]+=1
                    if n<2:missing[(role,condition)]+=1
                    for agent in range(1,n):
                        initial=pair[agent,0].copy();sx,sd=local[agent]
                        _,audit=register(sx,sd,target_xy,target_desc,initial,seed=303+index)
                        observable,matches,spatial=observable_features(sx,sd,target_xy,target_desc,initial,audit,bounds,303+index*4)
                        if feature_names is None:feature_names=list(observable)
                        if list(observable)!=feature_names:raise AssertionError('Observable schema changed')
                        metadata={k:item[k] for k in ('role','official_source','scene_id','dataset_index','timestamp_key')}
                        metadata.update(sender_id=str(ids[agent]),receiver_id=str(ids[0]))
                        metadata['group_id']=hashlib.sha256(json.dumps([source,item['scene_id'],item['timestamp_key']],sort_keys=True).encode()).hexdigest()[:24]
                        sample_id=sample_identifier(metadata,condition)
                        if sample_id in seen_ids:raise AssertionError('Duplicate sample ID')
                        seen_ids.add(sample_id)
                        applied_packet=encode_correction(audit['delta'],feedback,sender_id=ids[agent],receiver_id=ids[0],frame=index)
                        applied_delta=decode_correction(applied_packet,feedback,sender_id=ids[agent],receiver_id=ids[0],frame=index)
                        applied=matrix(applied_delta)@initial;candidate=None
                        if observable['candidate_eligible']:
                            candidate_packet=encode_correction(audit['proposed_delta'],feedback,sender_id=ids[agent],receiver_id=ids[0],frame=index)
                            candidate=matrix(decode_correction(candidate_packet,feedback,sender_id=ids[agent],receiver_id=ids[0],frame=index))@initial
                        # No true transform or injected scale is read until all
                        # observable features and candidate actions are complete.
                        truth=dataset.clean_snapshot['ego']['pairwise_t_matrix'][agent,0]
                        target=offline_labels(initial,applied,candidate,truth)
                        observations.write(json.dumps(dict(sample_id=sample_id,metadata=metadata,features=observable,
                            communication=dict(summary_bytes=len(feedback),original_applied_correction_bytes=len(applied_packet),
                                scope='Per-neighbor unicast application bytes only; configuration/pose streams/network overhead excluded. Counterfactual candidate packets are offline evaluations.')),allow_nan=False)+'\n')
                        labels.write(json.dumps(dict(sample_id=sample_id,condition=condition,labels=target),allow_nan=False)+'\n')
                        stream=BytesIO();np.savez_compressed(stream,source_xy=sx,source_desc=sd,receiver_xy=target_xy,receiver_desc=target_desc,initial=initial,matches=matches)
                        arrays_zip.writestr(sample_id+'.npz',stream.getvalue());arrays_zip.writestr(sample_id+'_summary.bin',feedback);arrays_zip.writestr(sample_id+'_applied.bin',applied_packet)
                        stream=BytesIO();np.savez_compressed(stream,clean_transform=truth,injected_xy_std=variable.scales[0],injected_yaw_std=variable.scales[1])
                        evaluation_zip.writestr(sample_id+'.npz',stream.getvalue())
                        counts[(role,condition,'agent_frames')]+=1
                        counts[(role,condition,'summary_bytes')]+=len(feedback)
                        counts[(role,condition,'applied_correction_bytes')]+=len(applied_packet)
                        labels_count[(role,condition,target['candidate_outcome']['dominance'] if target['candidate_outcome'] is not None else 'candidate_unavailable')]+=1
                    if tree_hash(batch)!=before_hash:raise AssertionError('Input batch changed')
                print(role,condition,'base_frames:',counts[(role,condition,'base_frames')],'agent_frames:',counts[(role,condition,'agent_frames')],flush=True)
    if any(not torch.equal(value.detach().cpu(),state[k]) for k,value in model.state_dict().items()):raise AssertionError('Frozen model changed')
    if baseline_release.source_hashes(upstream)!=original_sources or any(sha(Path(p))!=v for p,v in baseline.items()):raise AssertionError('Original source/checkpoint changed')
    verify()
    save(out/'feature_schema.json',dict(allowed_feature_names=feature_names,forbidden_inputs=['metadata.*','condition','injected_std','true_pose','scene_id','role','sample_id','group_id','offline_labels'],
        scope='Only features object is eligible as model input. IDs/metadata are for grouping, never predictors. Fit scalers on fit scenes only.'))
    warnings=[]
    for role in plan['selected_scenes']:
        classes={k[2] for k,value in labels_count.items() if k[0]==role and k[2]!='candidate_unavailable' and value>0}
        if len(classes)<2:warnings.append(role+': insufficient candidate outcome diversity; no automatic resampling/training')
    report=dict(status='RELIABILITY_SCENE_DATA_PILOT_COMPLETED',sample_count=len(seen_ids),base_frames=plan['base_frames'],
        observation_passes=sum(v for k,v in counts.items() if k[2]=='base_frames'),counts={'/'.join(k):v for k,v in counts.items()},
        candidate_label_counts={'/'.join(k):v for k,v in labels_count.items()},no_remote_frames={'/'.join(k):v for k,v in missing.items()},
        scene_roles=plan['selected_scenes'],official_test_sampled=False,training=False,training_ready=False,label_diversity_warnings=warnings,AP_evaluated=False,
        files_sha256={name:sha(out/name) for name in ('observables.jsonl','labels.jsonl','observations.zip','evaluation_only.zip','feature_schema.json','plan.json','provenance.json')},
        scope='Small synchronous geometry-data pilot. Module holdout scene disjoint; frozen perception backbone may have seen its training scenes. Official test excluded. Not calibrated reliability, task utility or unseen full-system validation. Missing/one-class labels require review, not automatic model training.')
    save(out/'result.json',report)
    for role in plan['selected_scenes']:
        summary={name:sum(v for k,v in labels_count.items() if k[0]==role and k[2]==name) for name in ('joint_improvement','joint_harm','mixed','neutral','candidate_unavailable')}
        print(role,'candidate_labels:',summary)
    if warnings:print('label_diversity_warnings:',warnings)
    print(report['status'],'samples:',len(seen_ids),'official_test_sampled: False','full_result:',out/'result.json',flush=True)


if __name__=='__main__':main()
