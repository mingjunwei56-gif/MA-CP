"""Paired geometry comparison: unchanged pose, existing ICP, official unweighted CoAlign.

Same frame/noisy transforms/selected point arrays for both methods. Not AP.
CoAlign uses genuine independent single-agent detections, including ego.
"""
import argparse
import bisect
import collections
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from probe_pose_icp import own_points, select_points, project, lift, metric
from pose_icp import planar_icp


def component_from_ego(corners, transforms, gate):
    centers=[project(box.mean(axis=1),t) if len(box) else np.empty((0,3)) for box,t in zip(corners,transforms)]
    edges={i:set() for i in range(len(centers))}
    for i in range(len(centers)):
        for j in range(i):
            if len(centers[i]) and len(centers[j]):
                distance=np.linalg.norm(centers[i][:,None]-centers[j][None],axis=2)
                if np.any(distance<gate):edges[i].add(j);edges[j].add(i)
    reached={0};pending=[0]
    while pending:
        for j in edges[pending.pop()]-reached:
            reached.add(j);pending.append(j)
    return sorted(reached)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream-root',required=True)
    p.add_argument('--model_dir',required=True)
    p.add_argument('--epoch',type=int,default=26)
    p.add_argument('--frames',type=int,default=10)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--position-std',type=float,required=True)
    p.add_argument('--yaw-std',type=float,required=True)
    p.add_argument('--pose-seed',type=int,default=303)
    p.add_argument('--grid-m',type=float,required=True)
    p.add_argument('--max-points',type=int,required=True)
    p.add_argument('--correspondence-m',type=float,required=True)
    p.add_argument('--min-pairs',type=int,required=True)
    p.add_argument('--min-overlap',type=float,required=True)
    p.add_argument('--max-translation-m',type=float,required=True)
    p.add_argument('--max-yaw-deg',type=float,required=True)
    p.add_argument('--coalign-cluster-m',type=float,default=1.5,
                   help='Official box_align_v2 default, not deployment noise scale')
    p.add_argument('--coalign-iterations',type=int,default=100)
    opt=p.parse_args()
    assert opt.frames>0 and opt.grid_m>0 and opt.max_points>=opt.min_pairs
    assert min(opt.position_std,opt.yaw_std)>=0 and opt.coalign_cluster_m>0
    out=Path(opt.output_dir).resolve();assert not out.exists(),'Use new directory'
    root=Path(opt.upstream_root).resolve();sys.path.insert(0,str(root))
    from opencood.models.sub_modules.box_align_v2 import box_alignment_relative_sample_np
    from opencood.utils.transformation_utils import x_to_world
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils
    from opencood.data_utils.datasets import build_dataset
    from pose_dataset import PoseErrorDataset
    assert torch.cuda.is_available(),'GPU needed for independent detections'
    random.seed(303);np.random.seed(303);torch.manual_seed(303);torch.cuda.manual_seed_all(303)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    cfg=load_yaml(None,opt)
    for key in ('root_dir','validate_dir','test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(root/cfg[key])
    cfg['validate_dir']=cfg['test_dir'];cfg['fusion']['core_method']='intermediatelate'
    assert not cfg.get('noise_setting',{}).get('add_noise',False)
    base=build_dataset(cfg,visualize=False,train=False);assert not base.proj_first
    dataset=PoseErrorDataset(base,opt.position_std,opt.yaw_std,opt.pose_seed)
    model=train_utils.create_model(cfg)
    epoch,model=train_utils.load_saved_model(opt.model_dir,model,epoch=opt.epoch)
    model.cuda().eval()
    settings=dict(correspondence_m=opt.correspondence_m,min_pairs=opt.min_pairs,
                  min_overlap=opt.min_overlap,max_translation_m=opt.max_translation_m,
                  max_yaw_deg=opt.max_yaw_deg)
    out.mkdir(parents=True)
    (out/'arguments.json').write_text(json.dumps(vars(opt),indent=2),encoding='utf8')
    rows=[]
    with (out/'agent_audit.jsonl').open('w',encoding='utf8') as audit,torch.no_grad():
        for frame in range(min(opt.frames,len(dataset))):
            batch=dataset.collate_batch_test([dataset[frame]])
            ids=list(batch);assert ids[0]=='ego'
            estimated=[c['transformation_matrix'].cpu().numpy().astype(float) for c in batch.values()]
            poses=np.stack([c['lidar_pose'][0].cpu().numpy().astype(float) for c in batch.values()])
            assert np.max(np.abs(estimated[0]-np.eye(4)))<1e-5
            points=[select_points(own_points(c),opt.grid_m,opt.max_points) for c in batch.values()]
            corners=[];detection_start=time.perf_counter()
            for agent,content in batch.items():
                inp=dict(content);inp['_ego_flag']=False
                prediction=model(train_utils.to_device(inp,torch.device('cuda')))
                # Decode in sender LOCAL frame; never use already fused ego output.
                local=dict(content);local['transformation_matrix']=torch.eye(4,device='cuda')
                local['anchor_box']=local['anchor_box'].cuda()
                boxes,scores=base.post_processor.post_process({'ego':local},{'ego':prediction})
                corners.append(np.empty((0,8,3),dtype=np.float32) if boxes is None else boxes.cpu().numpy())
            torch.cuda.synchronize();detection_seconds=time.perf_counter()-detection_start
            active=component_from_ego(corners,estimated,opt.coalign_cluster_m)
            corrected_graph=[t.copy() for t in estimated]
            graph_reason='no_ego_connected_landmarks'
            graph_start=time.perf_counter()
            if len(active)>1:
                refined=box_alignment_relative_sample_np([corners[i] for i in active],poses[active].copy(),
                    uncertainty_list=None,use_uncertainty=False,thres=opt.coalign_cluster_m,
                    max_iterations=opt.coalign_iterations)
                if refined.shape!=(len(active),3) or not np.isfinite(refined).all():
                    raise RuntimeError('Nonfinite/incorrect graph optimizer output')
                world_ego=np.asarray(x_to_world(poses[0]),dtype=float)
                for j,i in enumerate(active):
                    if i==0:continue
                    pose=poses[i].copy();pose[[0,1,4]]=refined[j]
                    corrected_graph[i]=np.linalg.solve(world_ego,x_to_world(pose))
                graph_reason='official_unweighted_graph'
            graph_seconds=time.perf_counter()-graph_start
            scene=bisect.bisect_right(base.len_record,frame)
            for i in range(1,len(ids)):
                registration_start=time.perf_counter()
                delta,icp_report=planar_icp(project(points[i],estimated[i])[:,:2],points[0][:,:2],**settings)
                icp_seconds=time.perf_counter()-registration_start
                candidates={'none':estimated[i], 'icp_xy':lift(delta)@estimated[i],
                            'coalign_unweighted':corrected_graph[i]}
                graph_delta=corrected_graph[i]@np.linalg.inv(estimated[i])
                graph_move=np.linalg.norm(graph_delta[:2,3])
                graph_yaw=abs(np.rad2deg(np.arctan2(graph_delta[1,0],graph_delta[0,0])))
                graph_accepted=i in active and len(active)>1
                reason=graph_reason if graph_accepted else 'not_connected_to_ego'
                if graph_move>opt.max_translation_m or graph_yaw>opt.max_yaw_deg:
                    candidates['coalign_unweighted']=estimated[i];graph_accepted=False;reason='correction_limit_exceeded'
                # Clean transform enters only evaluation, never either optimizer.
                truth=batch[ids[i]]['transformation_matrix_clean'].cpu().numpy().astype(float)
                errors={name:dict(zip(('xy_error_m','yaw_error_deg'),metric(t,truth))) for name,t in candidates.items()}
                row=dict(frame=frame,scenario_index=scene,sender=str(ids[i]),errors=errors,
                         icp=icp_report,coalign_accepted=graph_accepted,coalign_reason=reason,
                         single_agent_box_counts=[len(c) for c in corners],
                         independent_detection_seconds=detection_seconds,
                         frame_graph_seconds=graph_seconds,icp_seconds=icp_seconds,
                         point_input_sha256=hashlib.sha256(points[i].tobytes()).hexdigest(),
                         box_input_sha256=hashlib.sha256(corners[i].tobytes()).hexdigest(),
                         noisy_transform_sha256=hashlib.sha256(estimated[i].tobytes()).hexdigest(),
                         extra_xyz_fp32_bytes_estimate=int(points[i].size*4),
                         local_box_corner_fp32_bytes=int(corners[i].size*4))
                rows.append(row);audit.write(json.dumps(row)+'\n');audit.flush()
            print(f'Checked frame {frame+1}',flush=True)
    assert rows
    summary=dict(checked_agent_frames=len(rows),epoch=epoch,methods={})
    for name in ('none','icp_xy','coalign_unweighted'):
        summary['methods'][name]=dict(
            mean_xy_error_m=float(np.mean([r['errors'][name]['xy_error_m'] for r in rows])),
            mean_yaw_error_deg=float(np.mean([r['errors'][name]['yaw_error_deg'] for r in rows])),
            translation_worsened_vs_input=sum(r['errors'][name]['xy_error_m']>r['errors']['none']['xy_error_m']+1e-6 for r in rows))
    summary.update(icp_accepted=sum(r['icp']['accepted'] for r in rows),
                   coalign_accepted=sum(r['coalign_accepted'] for r in rows),
                   coalign_reasons=dict(collections.Counter(r['coalign_reason'] for r in rows)),
                   scope='Geometry only, synchronous. Official CoAlign unweighted optimizer with CoSDH independent detections, ego-connected subgraph and correction-limit fallback; not full learned-uncertainty CoAlign. ICP requires extra remote points. Byte counts are input estimates, not on-air costs. Detection/graph times are per-frame repeated in each row; do not sum across sender rows.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2));print('POSE_COMPARISON_OK',flush=True)


if __name__=='__main__':main()
