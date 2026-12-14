"""Read four past ego density inputs; leave current data and CPU RNG unchanged."""
import bisect
from collections import OrderedDict
import copy
import numpy as np
import torch
import age_support
from feedback_data import preserve_rng,tree_hash,common_indices,joint

class MultiAgeFeedbackDataset:
    def __init__(self,base,ages):
        if base.train or base.proj_first or list(ages)!=[1,2,3,4]:raise ValueError('Sender-local test data and ages1..4 required')
        self.base=base;self.ages=tuple(ages);self.audit=[];self.feedback=None
    def __len__(self):return len(self.base)
    def __getattr__(self,name):return getattr(self.base,name)
    def __getitem__(self,index):
        scene=bisect.bisect_right(self.base.len_record,index);start=0 if scene==0 else self.base.len_record[scene-1]
        if index-max(self.ages)<start:raise ValueError('Feedback history crosses scene boundary')
        item=self.base[index];ego_id=item['ego']['cav_id_list'][0]
        current_pose=np.array(item['ego']['lidar_poses'][0],dtype=float).copy();before=tree_hash(item)
        histories={};audits={}
        for age in self.ages:
            source_index=index-age
            with preserve_rng():
                raw=self.base.retrieve_base_data(source_index)
                if ego_id not in raw:raise ValueError('Historical receiver identity unavailable')
                only_ego=OrderedDict([(ego_id,copy.deepcopy(raw[ego_id]))]);only_ego[ego_id]['ego']=True
                old=self.base.get_item_test(only_ego,source_index)
                old_pose=np.array(old['ego']['lidar_poses'][0],dtype=float).copy()
                old_batch=self.base.collate_batch_test([old])['ego']['processed_lidar']
                coords=old_batch['voxel_coords'].detach().cpu().clone();counts=old_batch['voxel_num_points'].detach().cpu().clone()
            if coords.ndim!=2 or coords.shape[1]!=4 or not torch.all(coords[:,0]==0):raise AssertionError('History must contain receiver-only voxels')
            histories[age]=dict(frame=index,source_frame=source_index,receiver_id=str(ego_id),scene=scene,
                current_pose=current_pose.copy(),source_pose=old_pose,voxel_coords=coords,voxel_num_points=counts)
            audits[str(age)]=dict(source_frame=source_index,historical_pose=old_pose.tolist(),
                historical_density_inputs_sha256=tree_hash(dict(coords=coords,counts=counts)))
        if tree_hash(item)!=before:raise AssertionError('Historical extraction changed current item')
        self.feedback=histories
        self.audit.append(dict(frame=index,receiver_id=str(ego_id),scene=scene,current_pose=current_pose.tolist(),histories=audits,
            current_item_sha256=before,fixed_inputs_sha256=tree_hash(joint.fixed_inputs(item)),clean_links_sha256=tree_hash(joint.topology(item))))
        return item
