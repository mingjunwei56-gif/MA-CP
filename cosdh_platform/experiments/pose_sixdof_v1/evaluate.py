"""One frozen original-CoSDH six-DOF condition, original inference/AP path."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from zipfile import ZipFile,ZIP_STORED
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

from pose6_dataset import SixJointDataset,OriginalJointDataset,PlainDataset,common_indices
from plan import case_plan
from se3_release import HERE,read,save,sha,verify,check_baseline,source_hashes


def ego_inference(batch,model,dataset):
    original=batch['ego'];ego=dict(original);lidar=original['processed_lidar'];keep=lidar['voxel_coords'][:,0]==0
    ego['processed_lidar']={k:v[keep] if k in ('voxel_features','voxel_coords','voxel_num_points') else v for k,v in lidar.items()}
    ego['record_len']=torch.ones_like(original['record_len']);ego['pairwise_t_matrix']=original['pairwise_t_matrix'][:,:1,:1];ego['_ego_flag']=True
    output=model(ego);pred,score,gt=dataset.post_process({'ego':original},{'ego':output})
    if not torch.equal(gt,dataset.post_processor.generate_gt_bbx({'ego':original},project_to_ego=False)):raise AssertionError('Ego reference changed GT')
    return dict(pred_box_tensor=pred,pred_score=score,gt_box_tensor=gt)


def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream-root',type=Path,required=True);p.add_argument('--model-dir',dest='model_dir',type=Path,required=True)
    p.add_argument('--case',required=True);p.add_argument('--frames',type=int,default=10);p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
    release=verify();settings=read(HERE/'settings.json');cases={c['name']:c for c in case_plan(settings)}
    if args.case not in cases or args.frames<0:p.error('Choose a declared case and nonnegative frame limit')
    condition=cases[args.case];upstream=args.upstream_root.resolve();args.model_dir=args.model_dir.resolve();out=args.output_dir.resolve()
    if out.exists():raise FileExistsError(out)
    baseline=check_baseline(args.model_dir);sources=source_hashes(upstream)
    if not torch.cuda.is_available() or os.environ.get('PYTHONHASHSEED')!='0':raise RuntimeError('Server CUDA/PYTHONHASHSEED0 required; use run.py')
    sys.path.insert(0,str(upstream))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils,inference_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.utils import eval_utils
    cfg=load_yaml(None,args)
    for key in ('root_dir','validate_dir','test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(upstream/cfg[key])
    cfg['validate_dir']=cfg['test_dir'];cfg['fusion']['core_method']='intermediatelate'
    if cfg.get('noise_setting',{}).get('add_noise',False) or 'box_align'in cfg:raise ValueError('Disable built-in noise/correction')
    model=train_utils.create_model(cfg);state=torch.load(args.model_dir/'net_epoch26.pth',map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);model.cuda().eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    random.seed(303);np.random.seed(303);torch.manual_seed(303);torch.cuda.manual_seed_all(303);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    base=build_dataset(cfg,visualize=True,train=False)
    if base.proj_first or base.train:raise ValueError('Require original sender-local test inputs')
    indices=common_indices(base.len_record,settings['common_history_margin'])
    if not args.frames and len(indices)!=settings['expected_full_frames']:raise ValueError('Unexpected common frame set')
    if args.frames:indices=indices[:args.frames]
    if not condition['inject']:dataset=PlainDataset(base)
    elif condition['adapter']=='legacy':dataset=OriginalJointDataset(base,condition['age'],condition['std']['x'],condition['std']['yaw'],settings['seed'])
    else:dataset=SixJointDataset(base,condition['age'],condition['std'],settings['seed'])
    loader=DataLoader(Subset(dataset,indices),batch_size=1,num_workers=0,shuffle=False,collate_fn=dataset.collate_batch_test)
    out.mkdir(parents=True,exist_ok=False);save(out/'frame_indices.json',indices)
    save(out/'provenance.json',dict(condition=condition,settings=settings,baseline=baseline,source_sha256=release,original_source_sha256=sources,training=False))
    stats={v:dict(tp=[],fp=[],gt=0,score=[]) for v in (.3,.5,.7)};gt_hash=hashlib.sha256();input_hash=hashlib.sha256();link_hash=hashlib.sha256();completed=0
    path_max=dict(full_pairwise_max_abs=0.,native_bev_affine_max_abs=0.,late_transform_max_abs=0.);path_changed={k:0 for k in path_max}
    with torch.no_grad(),(out/'frames.jsonl').open('x',encoding='utf-8') as log,ZipFile(out/'predictions.zip','x',compression=ZIP_STORED,allowZip64=True) as archive:
        for position,batch in enumerate(loader):
            if batch is None:raise RuntimeError('Invalid common frame')
            audit=dataset.audit[-1];index=indices[position]
            if audit['frame']!=index:raise AssertionError('Frame audit mismatch')
            batch=train_utils.to_device(batch,torch.device('cuda'))
            result=inference_utils.inference_late_fusion(batch,model,dataset) if condition['mode']=='collaborative' else ego_inference(batch,model,dataset)
            gt=result['gt_box_tensor'].detach().cpu().contiguous().numpy();gt_hash.update(str((position,gt.shape)).encode());gt_hash.update(gt.tobytes())
            input_hash.update(f"{index}:{audit['fixed_inputs_sha256']}".encode());link_hash.update(f"{index}:{audit['clean_links_sha256']}".encode())
            for iou in stats:eval_utils.caluclate_tp_fp(result['pred_box_tensor'],result['pred_score'],result['gt_box_tensor'],stats,iou)
            stream=BytesIO();pred,score=result['pred_box_tensor'],result['pred_score']
            np.savez_compressed(stream,pred_boxes=np.empty((0,8,3),dtype=np.float32) if pred is None else pred.detach().cpu().numpy(),
                pred_scores=np.empty(0,dtype=np.float32) if score is None else score.detach().cpu().numpy(),gt_boxes=gt)
            archive.writestr(f'{position:06d}.npz',stream.getvalue());log.write(json.dumps(audit,allow_nan=False)+'\n')
            pose=audit['pose']
            if pose and condition['adapter']=='sixdof':
                for errors in pose['remote_errors'].values():
                    for axis,key in zip(('x','y','z','roll','yaw','pitch'),('dx_m','dy_m','dz_m','droll_deg','dyaw_deg','dpitch_deg')):
                        if not condition['std'][axis] and errors[key]!=0:raise AssertionError('Disabled noise axis changed: '+axis)
                for key,v in pose['path_changes'].items():path_max[key]=max(path_max[key],v);path_changed[key]+=int(v>0)
            completed+=1
            if completed%100==0:print(f'Completed {completed}/{len(indices)}',flush=True)
    ap=eval_utils.eval_final_results(stats,str(out),infer_info=condition['name'])
    if completed!=len(indices) or any(not torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items()):raise AssertionError('Incomplete evaluation or changed frozen model')
    if source_hashes(upstream)!=sources or any(sha(p)!=h for p,h in baseline.items()):raise AssertionError('Original source/checkpoint changed')
    verify()
    result=dict(status='ORIGINAL_COSDH_SIXDOF_CASE_OK',condition=condition,epoch=26,seed=settings['seed'],completed_frames=completed,
        gt_sha256=gt_hash.hexdigest(),frame_indices_sha256=hashlib.sha256(json.dumps(indices).encode()).hexdigest(),fixed_inputs_sha256=input_hash.hexdigest(),clean_links_sha256=link_hash.hexdigest(),
        ap30=ap[0],ap50=ap[1],ap70=ap[2],invariant_audit_frames=len(dataset.audit),path_max=path_max if condition['adapter']=='sixdof' and condition['inject'] else None,
        path_changed_frames=path_changed if condition['adapter']=='sixdof' and condition['inject'] else None,scope=settings['scope'],time_basis=settings['time_basis'],metric_scope=settings['metric_scope'])
    save(out/'result.json',result);print(result['status'],condition['name'],f'frames={completed} AP50={ap[1]:.6f} AP70={ap[2]:.6f}',flush=True)


if __name__=='__main__':main()
