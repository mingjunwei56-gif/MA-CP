"""Full pose-parameter noise; preserve legacy x/y/yaw random stream exactly."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
from plan import AXES

HERE=Path(__file__).resolve().parent


def reference(name,folder,file):
    spec=importlib.util.spec_from_file_location(name,HERE.parent/folder/file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


joint=reference('_sixdof_original_joint','joint_spatiotemporal_v1','joint_dataset.py')
OriginalJointDataset=joint.JointDataset
common_indices=joint.common_indices;tree_hash=joint.tree_hash;fixed_inputs=joint.fixed_inputs;topology=joint.topology
ERROR_KEYS=('dx_m','dy_m','dz_m','droll_deg','dyaw_deg','dpitch_deg')


def checked_std(std):
    if set(std)!=set(AXES) or any(not np.isfinite(v) or v<0 for v in std.values()):raise ValueError('Six nonnegative finite pose standard deviations required')
    return {k:float(std[k]) for k in AXES}


def affine(pair,params):
    from opencood.utils.transformation_utils import normalize_pairwise_tfm
    args=params['model']['args'];grid=args['point_pillar_scatter']['grid_size']
    value=torch.as_tensor(np.array(pair,copy=True),dtype=torch.float32).unsqueeze(0)
    return normalize_pairwise_tfm(value,int(grid[1]),int(grid[0]),float(args['voxel_size'][0])).cpu().numpy()


class SixDofPoseDataset(joint.PoseErrorDataset):
    def __init__(self,dataset,std,seed):
        self.std=checked_std(std)
        super().__init__(dataset,self.std['x'] if self.std['x']==self.std['y'] else 0.,self.std['yaw'],seed)
    def __getitem__(self,index):
        from opencood.utils.transformation_utils import x_to_world
        item=self.base[index];ego_id=item['ego']['cav_id_list'][0]
        before={key:(content['pairwise_t_matrix'].copy(),content['transformation_matrix'].copy()) for key,content in item.items()}
        estimated={ego_id if key=='ego' else key:np.array(content['lidar_poses'][0],dtype=float).copy() for key,content in item.items()}
        legacy_rng=np.random.default_rng(np.random.SeedSequence([self.seed,index,2]))
        extra_rng=np.random.default_rng(np.random.SeedSequence([self.seed,index,6]));errors={}
        for agent in sorted(estimated,key=str):
            if agent==ego_id:continue
            if self.std['x']==self.std['y']:xy=legacy_rng.normal(0,self.std['x'],size=2)
            else:xy=legacy_rng.normal(0,1,size=2)*[self.std['x'],self.std['y']]
            yaw=float(legacy_rng.normal(0,self.std['yaw']))
            z,roll,pitch=extra_rng.normal(0,1,size=3)*[self.std['z'],self.std['roll'],self.std['pitch']]
            estimated[agent][:2]+=xy;estimated[agent][4]+=yaw
            # Do not add extra zeros to legacy components (including signed zero).
            for axis,slot,value in (('z',2,z),('roll',3,roll),('pitch',5,pitch)):
                if self.std[axis]>0:estimated[agent][slot]+=value
            errors[str(agent)]=dict(zip(ERROR_KEYS,map(float,(xy[0],xy[1],z,roll,yaw,pitch))))
        if any(self.std.values()):
            world={agent:x_to_world(pose) for agent,pose in estimated.items()};ego_world=world[ego_id]
            for key,content in item.items():
                ids=content['cav_id_list'];content['lidar_poses']=np.array([estimated[a] for a in ids]);pair=content['pairwise_t_matrix'].copy()
                for i,source in enumerate(ids):
                    for j,dest in enumerate(ids):pair[i,j]=np.linalg.solve(world[dest],world[source])
                content['pairwise_t_matrix']=pair;agent=ego_id if key=='ego' else key
                content['transformation_matrix']=np.linalg.solve(ego_world,world[agent])
        paths=dict(full_pairwise_max_abs=0.,native_bev_affine_max_abs=0.,late_transform_max_abs=0.)
        for key,content in item.items():
            old_pair,old_late=before[key]
            paths['full_pairwise_max_abs']=max(paths['full_pairwise_max_abs'],float(np.max(np.abs(content['pairwise_t_matrix']-old_pair))))
            paths['native_bev_affine_max_abs']=max(paths['native_bev_affine_max_abs'],float(np.max(np.abs(affine(content['pairwise_t_matrix'],self.base.params)-affine(old_pair,self.base.params)))))
            paths['late_transform_max_abs']=max(paths['late_transform_max_abs'],float(np.max(np.abs(content['transformation_matrix']-old_late))))
        self.audit.append(dict(frame=index,remote_errors=errors,std=self.std,pose_order=list(AXES),path_changes=paths))
        return item


class SixJointDataset(OriginalJointDataset):
    def __init__(self,base,age,std,seed):
        if age not in (0,1):raise ValueError('Declared saved-frame ages are0 and1')
        self.history=joint.AuditedAgeDataset(base,age);self.pose=SixDofPoseDataset(self.history,std,seed);self.audit=[]


class PlainDataset:
    def __init__(self,base):self.base=base;self.audit=[]
    def __getattr__(self,name):return getattr(self.base,name)
    def __len__(self):return len(self.base)
    def __getitem__(self,index):
        item=self.base[index];self.audit.append(dict(frame=index,history=None,pose=None,
            fixed_inputs_sha256=tree_hash(fixed_inputs(item)),clean_links_sha256=tree_hash(topology(item))))
        return item
