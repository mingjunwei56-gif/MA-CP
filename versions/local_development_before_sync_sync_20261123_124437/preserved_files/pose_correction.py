"""Inference-only pose correction; never accesses clean poses, GT or injected errors."""
import time
import numpy as np
import torch
from pose_icp import planar_icp
from probe_pose_icp import own_points, select_points, project, lift
from probe_pose_comparison import component_from_ego


def original_link_keys(batch):
    """Existing ego candidate IDs encode original range selection; no GT lookup."""
    allowed={str(agent) for agent in batch['ego']['cav_id_list']}
    return {'ego'} | {key for key in batch if key!='ego' and str(key) in allowed}


def apply_relative_transforms(batch, corrected):
    """One common ego-relative frame for ALL feature and box transforms."""
    from opencood.utils.transformation_utils import x_to_world
    ego_actual=batch['ego']['cav_id_list'][0]
    actual_to_key={ego_actual:'ego'}
    actual_to_key.update({key:key for key in batch if key!='ego'})
    ego_pose=batch['ego']['lidar_pose'][0].detach().cpu().numpy()
    world_ego=np.asarray(x_to_world(ego_pose),dtype=float)
    poses={}
    for key,content in batch.items():
        world=world_ego@corrected[key]
        pose=content['lidar_pose'][0].detach().cpu().numpy().copy()
        pose[:3]=world[:3,3]
        pose[4]=np.rad2deg(np.arctan2(world[1,0],world[0,0]))
        poses[key]=pose
    for key,content in batch.items():
        original=content['transformation_matrix']
        content['transformation_matrix']=torch.as_tensor(corrected[key],device=original.device,dtype=original.dtype)
        ids=content['cav_id_list']
        pair=content['pairwise_t_matrix'].clone()
        for i,source in enumerate(ids):
            for j,dest in enumerate(ids):
                transform=np.linalg.solve(corrected[actual_to_key[dest]],corrected[actual_to_key[source]])
                pair[0,i,j]=torch.as_tensor(transform,device=pair.device,dtype=pair.dtype)
        content['pairwise_t_matrix']=pair
        old_pose=content['lidar_pose']
        content['lidar_pose']=torch.as_tensor(np.stack([poses[actual_to_key[a]] for a in ids]),device=old_pose.device,dtype=old_pose.dtype)
    return batch


class PoseCorrection:
    def __init__(self, mode, options):
        self.mode=mode;self.options=options;self.audit=[]

    def apply(self,batch,model,dataset,frame):
        start=time.perf_counter()
        if self.mode=='identity':
            self.audit.append(dict(frame=frame,method=self.mode,accepted_agents=0,seconds=0.))
            return batch
        opt=self.options
        ids=list(batch);assert ids[0]=='ego'
        estimated={key:c['transformation_matrix'].detach().cpu().numpy().astype(float) for key,c in batch.items()}
        corrected={key:t.copy() for key,t in estimated.items()}
        eligible=original_link_keys(batch)
        reports={}
        if self.mode=='icp_xy':
            points={key:select_points(own_points(c),opt.pc_grid_m,opt.pc_max_points) for key,c in batch.items() if key in eligible}
            for key in ids[1:]:
                if key not in eligible:
                    reports[str(key)]=dict(accepted=False,reason='outside_original_ego_links')
                    continue
                delta,report=planar_icp(project(points[key],estimated[key])[:,:2],points['ego'][:,:2],
                    correspondence_m=opt.pc_correspondence_m,min_pairs=opt.pc_min_pairs,
                    min_overlap=opt.pc_min_overlap,max_translation_m=opt.pc_max_translation_m,
                    max_yaw_deg=opt.pc_max_yaw_deg)
                corrected[key]=lift(delta)@estimated[key]
                reports[str(key)]=dict(**report,extra_remote_xyz_fp32_bytes_estimate=int(points[key].size*4))
        elif self.mode=='coalign_unweighted':
            from opencood.models.sub_modules.box_align_v2 import box_alignment_relative_sample_np
            from opencood.utils.transformation_utils import x_to_world
            corners=[]
            poses=np.stack([c['lidar_pose'][0].detach().cpu().numpy().astype(float) for c in batch.values()])
            for key,content in batch.items():
                if key not in eligible:
                    corners.append(np.empty((0,8,3),dtype=np.float32))
                    continue
                inp=dict(content);inp['_ego_flag']=False
                prediction=model(inp)
                local=dict(content)
                local['transformation_matrix']=torch.eye(4,device=content['transformation_matrix'].device)
                boxes,_=dataset.post_processor.post_process({'ego':local},{'ego':prediction})
                corners.append(np.empty((0,8,3),dtype=np.float32) if boxes is None else boxes.detach().cpu().numpy())
            active=component_from_ego(corners,list(estimated.values()),opt.pc_cluster_m)
            if len(active)>1:
                refined=box_alignment_relative_sample_np([corners[i] for i in active],poses[active].copy(),
                    uncertainty_list=None,use_uncertainty=False,thres=opt.pc_cluster_m,max_iterations=opt.pc_graph_iterations)
                if refined.shape!=(len(active),3) or not np.isfinite(refined).all():
                    raise RuntimeError('Invalid CoAlign graph output')
                world_ego=np.asarray(x_to_world(poses[0]),dtype=float)
                for j,i in enumerate(active):
                    if i==0:continue
                    pose=poses[i].copy();pose[[0,1,4]]=refined[j]
                    corrected[ids[i]]=np.linalg.solve(world_ego,x_to_world(pose))
            for i,key in enumerate(ids[1:],1):
                delta=corrected[key]@np.linalg.inv(estimated[key])
                move=float(np.linalg.norm(delta[:2,3]))
                yaw=float(abs(np.rad2deg(np.arctan2(delta[1,0],delta[0,0]))))
                accepted=i in active and len(active)>1
                reason=('outside_original_ego_links' if key not in eligible else
                        'official_unweighted_graph' if accepted else 'not_connected_to_ego')
                if move>opt.pc_max_translation_m or yaw>opt.pc_max_yaw_deg:
                    corrected[key]=estimated[key];accepted=False;reason='correction_limit_exceeded'
                reports[str(key)]=dict(accepted=accepted,reason=reason,proposed_translation_m=move,
                                       proposed_yaw_deg=yaw,local_box_corner_fp32_bytes=int(corners[i].size*4))
        else:
            raise ValueError(self.mode)
        assert np.array_equal(corrected['ego'],estimated['ego'])
        assert all(np.isfinite(t).all() for t in corrected.values())
        # Preserve original tensors exactly if no accepted correction changed a pose.
        if any(not np.array_equal(corrected[key],estimated[key]) for key in ids):
            batch=apply_relative_transforms(batch,corrected)
        if batch['ego']['transformation_matrix'].is_cuda:torch.cuda.synchronize()
        self.audit.append(dict(frame=frame,method=self.mode,agents=reports,
                               original_link_restriction=True,
                               excluded_agents=[str(key) for key in ids[1:] if key not in eligible],
                               accepted_agents=sum(r['accepted'] for r in reports.values()),
                               seconds=time.perf_counter()-start))
        return batch
