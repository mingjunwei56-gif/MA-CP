"""Current features/boxes stay clean. Only receiver demand is stale/misregistered."""
import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from zipfile import ZipFile,ZIP_STORED
from age_support import MODE_AGES,REFERENCE_MODES,validate_plan
from age_release import HERE,ROOT,read,save,sha,verify,check_baseline,source_hashes
from age_analysis import zero_counts,mask_summary,describe,check_reference,validate_stress,compare_stress
from runtime_check import evaluation_env,require_cuda

def prediction_arrays(result):
    import numpy as np
    pred=result['pred_box_tensor'];score=result['pred_score']
    return dict(pred_boxes=np.empty((0,8,3),np.float32) if pred is None else pred.detach().cpu().numpy(),
        pred_scores=np.empty(0,np.float32) if score is None else score.detach().cpu().numpy(),gt_boxes=result['gt_box_tensor'].detach().cpu().contiguous().numpy())
def compare_arrays(a,b,context):
    import numpy as np
    if set(a)!=set(b) or any(a[k].dtype!=b[k].dtype or not np.array_equal(a[k],b[k]) for k in a):raise AssertionError('Prediction mismatch: '+context)
def load_prediction(archive,index):
    import numpy as np
    with np.load(BytesIO(archive.read(f'{index:06d}.npz')),allow_pickle=False) as values:return {k:values[k].copy() for k in values.files}
def write_prediction(archive,index,arrays):
    import numpy as np
    stream=BytesIO();np.savez_compressed(stream,**arrays);archive.writestr(f'{index:06d}.npz',stream.getvalue())
def equal_tree(a,b):
    import torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b
def ego_inference(batch,model,dataset):
    import torch
    original=batch['ego'];ego=dict(original);lidar=original['processed_lidar'];keep=lidar['voxel_coords'][:,0]==0
    ego['processed_lidar']={k:v[keep] if k in ('voxel_features','voxel_coords','voxel_num_points') else v for k,v in lidar.items()}
    ego['record_len']=torch.ones_like(original['record_len']);ego['pairwise_t_matrix']=original['pairwise_t_matrix'][:,:1,:1];ego['_ego_flag']=True
    output=model(ego);pred,score,gt=dataset.post_process({'ego':original},{'ego':output})
    if not torch.equal(gt,dataset.post_processor.generate_gt_bbx({'ego':original},project_to_ego=False)):raise AssertionError('Ego GT changed')
    return dict(pred_box_tensor=pred,pred_score=score,gt_box_tensor=gt)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--task',choices=('plan','smoke','evaluate'),default='plan');parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--prior-run',type=Path,default=HERE.parent/'joint_spatiotemporal_v1/runs/full_20261206_212103')
    parser.add_argument('--stress-run',type=Path,default=HERE.parent/'demand_feedback_stress_v1/runs/all_20261209_201754_406988');args=parser.parse_args()
    manifest=verify();settings=read(HERE/'settings.json');validate_plan(settings)
    if args.task=='plan':print(json.dumps(settings,ensure_ascii=False,indent=2));return
    if os.environ.get('PYTHONHASHSEED')!='0':os.execve(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED='0'))
    os.environ.update(evaluation_env())
    import numpy as np
    import torch
    from torch.utils.data import DataLoader,Subset
    from age_data import MultiAgeFeedbackDataset,tree_hash,common_indices
    from feedback_geometry import compare_masks
    from age_intervention import AgeStressIntervention as FeedbackIntervention
    runtime=require_cuda()
    from run import stamp,preflight
    preflight();out=(args.output_dir or HERE/'runs'/(args.task+'_'+stamp())).resolve()
    if out.exists():raise FileExistsError(out)
    stress_dir=args.stress_run.resolve()/'evaluate';stress_path=stress_dir/'result.json';stress=read(stress_path);validate_stress(stress)
    prior_dir=args.prior_run.resolve();prior=read(prior_dir/'partial_results.json');suite=read(prior_dir/'suite_result.json')
    if suite['status']!='JOINT_SPATIOTEMPORAL_FULL_OK' or suite['seed']!=303 or suite['epoch']!=26:raise ValueError('Completed original reference required')
    indices_prior=read(prior_dir/'clean/frame_indices.json')
    evidence=[prior_dir/'partial_results.json',prior_dir/'suite_result.json',prior_dir/'clean/frame_indices.json',prior_dir/'clean/predictions.zip',prior_dir/'ego/predictions.zip']
    evidence += [stress_path]+[stress_dir/old/'predictions.zip' for old in REFERENCE_MODES.values()]
    immutable={str(p):sha(p) for p in evidence}
    upstream=ROOT/'CoSDH-main';model_dir=upstream/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18';baseline=check_baseline(model_dir);sources=source_hashes(upstream)
    sys.path.insert(0,str(upstream))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils,inference_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.utils import eval_utils
    from opencood.utils.transformation_utils import normalize_pairwise_tfm,x_to_world
    cfg=load_yaml(None,argparse.Namespace(model_dir=str(model_dir)))
    for key in ('root_dir','validate_dir','test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(upstream/cfg[key])
    cfg['validate_dir']=cfg['test_dir'];cfg['fusion']['core_method']='intermediatelate'
    if cfg.get('noise_setting',{}).get('add_noise',False) or 'box_align' in cfg:raise ValueError('Disable built-in noise/correction')
    model=train_utils.create_model(cfg);state=torch.load(model_dir/'net_epoch26.pth',map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);model.cuda().eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    random.seed(settings['seed']);np.random.seed(settings['seed']);torch.manual_seed(settings['seed']);torch.cuda.manual_seed_all(settings['seed']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    base=build_dataset(cfg,visualize=True,train=False);dataset=MultiAgeFeedbackDataset(base,settings['history_ages'])
    indices=common_indices(base.len_record,settings['common_history_margin'])
    if indices!=indices_prior or len(indices)!=settings['expected_full_frames']:raise ValueError('Common frame set differs from prior baseline')
    full=args.task=='evaluate'
    if not full:indices=indices[:settings['smoke_frames']]
    loader=DataLoader(Subset(dataset,indices),batch_size=1,num_workers=0,shuffle=False,collate_fn=dataset.collate_batch_test)
    adapter=FeedbackIntervention(model,settings,normalize_pairwise_tfm,x_to_world);modes=settings['modes'];out.mkdir(parents=True,exist_ok=False)
    save(out/'provenance.json',dict(settings=settings,release_sha256=manifest,original_source_sha256=sources,baseline=baseline,prior_evidence_sha256=immutable,
        training=False,runtime=runtime,history_extraction='Original receiver-only preprocessing; CPU Python/NumPy/Torch RNG restored; no past GT/features enter selection.'))
    save(out/'frame_indices.json',indices)
    stats={m:{iou:dict(tp=[],fp=[],gt=0,score=[]) for iou in (.3,.5,.7)} for m in modes};totals={m:zero_counts() for m in modes};demand_totals={m:dict(cells=0,flipped=0,outside=0) for m in modes}
    gt_hash=hashlib.sha256();inputs_hash=hashlib.sha256();links_hash=hashlib.sha256();verified=dict(zero_identity=0,previous_clean=0,previous_ego=0,previous_pose_age0=0,previous_joint_age1=0,current_feature_confidence_geometry_and_late=0)
    with torch.no_grad(),ExitStack() as stack:
        frames=stack.enter_context((out/'frames.jsonl').open('x',encoding='utf-8'));clean_zip=stack.enter_context(ZipFile(prior_dir/'clean/predictions.zip'));ego_zip=stack.enter_context(ZipFile(prior_dir/'ego/predictions.zip'))
        stress_archives={name:stack.enter_context(ZipFile(stress_dir/old/'predictions.zip')) for name,old in REFERENCE_MODES.items()}
        archives={}
        for mode in modes:
            (out/mode).mkdir();archives[mode]=stack.enter_context(ZipFile(out/mode/'predictions.zip','x',compression=ZIP_STORED,allowZip64=True))
        for position,raw in enumerate(loader):
            if raw is None:raise AssertionError('Missing current frame')
            index=indices[position];audit=dataset.audit[-1]
            inputs_hash.update(f"{index}:{audit['fixed_inputs_sha256']}".encode());links_hash.update(f"{index}:{audit['clean_links_sha256']}".encode())
            batch=train_utils.to_device(raw,torch.device('cuda'));fingerprint=tree_hash(batch);record=dict(frame=index,input_audit=audit,modes={})
            native_arrays=native_masks=native_inputs=native_feedback=native_late=None
            for mode in modes:
                if mode=='ego':
                    result=ego_inference(batch,model,dataset);arrays=prediction_arrays(result)
                    compare_arrays(arrays,load_prediction(ego_zip,position),'prior ego');verified['previous_ego']+=1
                    record['modes'][mode]=dict(feedback=None,masks_by_scale={})
                else:
                    with adapter.mode(mode,batch,dataset.feedback) as variant:result=inference_utils.inference_late_fusion(variant,model,dataset)
                    arrays=prediction_arrays(result)
                    if mode=='native_reference':
                        native_arrays=arrays;native_masks=adapter.masks;native_inputs=adapter.inputs;native_feedback=adapter.feedback_audit;native_late=adapter.late_outputs
                        compare_arrays(arrays,load_prediction(clean_zip,position),'prior clean');verified['previous_clean']+=1
                        gt_hash.update(str((position,arrays['gt_boxes'].shape)).encode());gt_hash.update(arrays['gt_boxes'].tobytes())
                    else:
                        if not equal_tree(native_inputs,adapter.inputs) or not equal_tree(native_feedback,adapter.feedback_audit) or not equal_tree(native_late,adapter.late_outputs):raise AssertionError('Feedback intervention changed current feature/confidence/geometry/late inputs')
                        verified['current_feature_confidence_geometry_and_late']+=1
                    if not np.array_equal(arrays['gt_boxes'],native_arrays['gt_boxes']):raise AssertionError('GT changed')
                    if mode=='zero_identity':
                        compare_arrays(arrays,native_arrays,'zero identity')
                        if not equal_tree(native_masks,adapter.masks):raise AssertionError('Zero feedback changed selection')
                        verified['zero_identity']+=1
                    if mode in stress_archives:
                        compare_arrays(arrays,load_prediction(stress_archives[mode],position),'previous maximum-error '+mode);verified['previous_'+mode]+=1
                    counts={str(s):compare_masks(native_masks[s],adapter.masks[s]) for s in native_masks}
                    for counts_scale in counts.values():
                        for key,value in counts_scale.items():totals[mode][key]+=value
                    meta=adapter.metadata;demand_totals[mode]['cells']+=meta['demand_cells'];demand_totals[mode]['flipped']+=meta['demand_flip_cells'];demand_totals[mode]['outside']+=meta['coverage']['outside_cells']
                    record['modes'][mode]=dict(feedback=meta,masks_by_scale=counts)
                if not np.array_equal(arrays['gt_boxes'],native_arrays['gt_boxes']):raise AssertionError('Ego/current GT changed')
                for iou in stats[mode]:eval_utils.caluclate_tp_fp(result['pred_box_tensor'],result['pred_score'],result['gt_box_tensor'],stats[mode],iou)
                write_prediction(archives[mode],position,arrays)
            if tree_hash(batch)!=fingerprint:raise AssertionError('Current batch mutated by demand intervention')
            frames.write(json.dumps(record,allow_nan=False)+'\n')
            save(out/'progress.json',dict(completed_frames=position+1,total_frames=len(indices),modes_per_frame=len(modes),last_dataset_index=index)) if (position+1)%25==0 or position+1==len(indices) else None
            if (position+1)%100==0:print(f'Completed {position+1}/{len(indices)} frames x{len(modes)} modes',flush=True)
    rows={}
    for mode in modes:
        ap=eval_utils.eval_final_results(stats[mode],str(out/mode),infer_info=mode)
        rows[mode]=dict(frames=len(indices),age_saved_frames=MODE_AGES.get(mode,0) if mode!='ego' else None,ap30=ap[0],ap50=ap[1],ap70=ap[2],selection=mask_summary(totals[mode]) if mode!='ego' else None,demand=demand_totals[mode] if mode!='ego' else None)
    indices_sha=hashlib.sha256(json.dumps(indices).encode()).hexdigest();errors=check_reference(rows,prior,indices_sha,inputs_hash.hexdigest(),links_hash.hexdigest(),gt_hash.hexdigest(),full)
    if verified!=dict(zero_identity=len(indices),previous_clean=len(indices),previous_ego=len(indices),previous_pose_age0=len(indices),previous_joint_age1=len(indices),current_feature_confidence_geometry_and_late=(len(modes)-2)*len(indices)):errors.append('incomplete_isolation_audits')
    if any(not torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items()):errors.append('frozen_model_changed')
    if source_hashes(upstream)!=sources or any(sha(p)!=h for p,h in {**baseline,**immutable}.items()):errors.append('source_or_prior_evidence_changed')
    verify();status='DEMAND_AGE_STRESS_REFERENCE_FAILED' if errors else 'DEMAND_AGE_STRESS_'+('EVALUATE' if full else 'SMOKE')+'_OK'
    report=dict(status=status,completed_frames=len(indices),epoch=26,seed=settings['seed'],results=rows,verified_frames=verified,
        reference_status='FAILED' if errors else 'MATCHED' if full else 'PREFIX_PREDICTIONS_BITWISE_MATCHED',reference_errors=errors,
        gt_sha256=gt_hash.hexdigest(),frame_indices_sha256=indices_sha,fixed_inputs_sha256=inputs_hash.hexdigest(),clean_links_sha256=links_hash.hexdigest(),
        diagnosis=describe(rows),settings=settings)
    errors.extend(compare_stress(report,stress,full))
    if errors:status='DEMAND_AGE_STRESS_REFERENCE_FAILED';report['status']=status;report['reference_status']='FAILED'
    report['stress_reference']=dict(status='FAILED' if errors else 'MATCHED' if full else 'AGE0_AGE1_PREFIX_BITWISE_MATCHED',source=str(stress_path),sha256=sha(stress_path),mode_mapping=REFERENCE_MODES)
    save(out/'result.json',report);lines=[status,f'frames={len(indices)} seed303; current feature/confidence/alignment/late unchanged']
    for mode,row in rows.items():
        selected='N/A' if row['selection'] is None or row['selection']['selected_fraction'] is None else f"{row['selection']['selected_fraction']:.2%}"
        line=f"{mode}: AP70={row['ap70']:.6f} change_pp={report['diagnosis']['groups'][mode]['change_vs_native_pp']:+.6f} selected={selected}"
        lines.append(line);print(line,flush=True)
    lines += [settings['scope'],settings['time_basis'],settings['accounting']];(out/'conclusions.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('zero/prior_clean/prior_ego bitwise:',verified['zero_identity'],verified['previous_clean'],verified['previous_ego'],'isolation_checks:',verified['current_feature_confidence_geometry_and_late'],flush=True)
    print('previous_pose_age0/joint_age1_bitwise:',verified['previous_pose_age0'],verified['previous_joint_age1'],'stress_reference:',report['stress_reference']['status'],flush=True)
    print(status,out/'result.json',flush=True)
    if errors:raise AssertionError(errors)

if __name__=='__main__':main()
