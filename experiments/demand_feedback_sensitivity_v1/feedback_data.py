"""Current inputs unchanged; extract past ego density inputs without RNG leakage."""
import bisect
from collections import OrderedDict
from contextlib import contextmanager
import copy
import importlib.util
from pathlib import Path
import random
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
def reference(name,folder,file):
    spec=importlib.util.spec_from_file_location(name,HERE.parent/folder/file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
joint=reference('_feedback_joint_reference','joint_spatiotemporal_v1','joint_dataset.py')
tree_hash=joint.tree_hash;common_indices=joint.common_indices

@contextmanager
def preserve_rng():
    states=(random.getstate(),np.random.get_state(),torch.get_rng_state())
    try:yield
    finally:random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2])

class FeedbackDataset:
    def __init__(self,base,age):
        if base.train or base.proj_first or age!=1:raise ValueError('Original sender-local test inputs and age1 required')
        self.base=base;self.age=age;self.audit=[];self.feedback=None
    def __len__(self):return len(self.base)
    def __getattr__(self,name):return getattr(self.base,name)
    def __getitem__(self,index):
        item=self.base[index];ego_id=item['ego']['cav_id_list'][0]
        current_pose=np.array(item['ego']['lidar_poses'][0],dtype=float).copy()
        scene=bisect.bisect_right(self.base.len_record,index);start=0 if scene==0 else self.base.len_record[scene-1]
        source_index=index-self.age
        if source_index<start:raise ValueError('Feedback history crosses scene boundary')
        before=tree_hash(item)
        # Past labels may be constructed by the original dataset, but only ego
        # voxel counts/coordinates and pose leave this block. No past GT enters selection.
        with preserve_rng():
            raw=self.base.retrieve_base_data(source_index)
            if ego_id not in raw:raise ValueError('Historical receiver identity unavailable')
            only_ego=OrderedDict([(ego_id,copy.deepcopy(raw[ego_id]))]);only_ego[ego_id]['ego']=True
            old=self.base.get_item_test(only_ego,source_index)
            old_pose=np.array(old['ego']['lidar_poses'][0],dtype=float).copy()
            old_batch=self.base.collate_batch_test([old])['ego']['processed_lidar']
            coords=old_batch['voxel_coords'].detach().cpu().clone();counts=old_batch['voxel_num_points'].detach().cpu().clone()
        if coords.ndim!=2 or coords.shape[1]!=4 or not torch.all(coords[:,0]==0):raise AssertionError('Historical density must contain only receiver voxels')
        if before!=tree_hash(item):raise AssertionError('Historical extraction changed current item')
        self.feedback=dict(frame=index,source_frame=source_index,receiver_id=str(ego_id),scene=scene,
            current_pose=current_pose,source_pose=old_pose,voxel_coords=coords,voxel_num_points=counts)
        self.audit.append(dict(frame=index,source_frame=source_index,receiver_id=str(ego_id),scene=scene,
            current_pose=current_pose.tolist(),historical_pose=old_pose.tolist(),
            historical_density_inputs_sha256=tree_hash(dict(coords=coords,counts=counts)),
            current_item_sha256=before,fixed_inputs_sha256=tree_hash(joint.fixed_inputs(item)),clean_links_sha256=tree_hash(joint.topology(item))))
        return item

def demand_map(scatter,counts,coords,threshold,device):
    counts=counts.to(device);coords=coords.to(device)
    if counts.numel()==0:raise ValueError('Original scatter cannot represent a completely empty voxel batch')
    if not torch.all(coords[:,0]==0):raise ValueError('Demand map requires receiver-only voxels')
    return (scatter(counts.unsqueeze(1),coords).float()<threshold).float()
