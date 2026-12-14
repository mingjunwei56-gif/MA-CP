"""Replace ONLY original Communication's req_mask argument; restore hooks on error."""
from contextlib import contextmanager
from types import MethodType
import numpy as np
import torch
from feedback_data import demand_map
from feedback_geometry import geometry,pose_error,sample_demand

class FeedbackIntervention:
    def __init__(self,model,settings,normalize,x_to_world):
        if model.training or len(model.fusion_net)!=3 or model.req_points_threshold!=settings['demand_points_threshold']:raise ValueError('Pinned3-scale eval model required')
        if any(m.fully or m.fuse_modules.__class__.__name__!='MaxFusion' for m in model.fusion_net):raise ValueError('Original sparse MaxFusion required')
        self.model=model;self.settings=settings;self.normalize=normalize;self.x_to_world=x_to_world;self.active=False
    @contextmanager
    def mode(self,name,batch,feedback):
        if self.active or name not in self.settings['modes'] or name=='ego':raise RuntimeError('Declared serial feedback mode required')
        ego=batch['ego'];n=int(ego['record_len'][0]);device=ego['processed_lidar']['voxel_coords'].device
        if ego['record_len'].numel()!=1:raise ValueError('Batch size1 required')
        self.masks={};self.inputs={};self.feedback_audit={};self.late_outputs={};originals=[];handles=[]
        variant={key:dict(content) for key,content in batch.items()}
        current=ego['processed_lidar'];keep=current['voxel_coords'][:,0]==0
        current_demand=demand_map(self.model.simple_scatter,current['voxel_num_points'][keep],current['voxel_coords'][keep],self.settings['demand_points_threshold'],device)
        old=name in ('feedback_age1','feedback_joint');noisy=name in ('feedback_pose','feedback_joint')
        source=demand_map(self.model.simple_scatter,feedback['voxel_num_points'],feedback['voxel_coords'],self.settings['demand_points_threshold'],device) if old else current_demand
        error=pose_error(self.settings['seed'],feedback['frame'],self.settings['feedback_pose_std']) if noisy else np.zeros(6)
        source_pose=feedback['source_pose'] if old else feedback['current_pose']
        matrix,reported=geometry(feedback['current_pose'],source_pose,error,self.x_to_world)
        if name in ('native_reference','zero_identity'):
            chosen=current_demand;coverage=dict(valid_cells=chosen.numel(),cells=chosen.numel(),outside_cells=0,affine=None)
        else:chosen,coverage=sample_demand(source,matrix,float(self.model.voxel_size[0]),self.normalize)
        self.metadata=dict(source_frame=feedback['source_frame'] if old else feedback['frame'],use_frame=feedback['frame'],receiver_id=feedback['receiver_id'],
            age_saved_frames=self.settings['feedback_age_frames'] if old else 0,source_pose=np.asarray(source_pose).tolist(),reported_pose=reported.tolist(),
            current_pose=np.asarray(feedback['current_pose']).tolist(),pose_error=dict(zip(self.settings['pose_order'],map(float,error))),
            backward4x4=matrix.tolist(),coverage=coverage,demand_flip_cells=int((chosen!=current_demand).sum()),demand_cells=chosen.numel())

        def capture_input(scale):
            def callback(module,args):
                if scale in self.inputs:raise AssertionError('Duplicate scale')
                x,psm,lengths,affine,request=args
                if not torch.equal(lengths,ego['record_len']) or not torch.equal(request[:1],current_demand):raise AssertionError('Original request/input changed')
                self.inputs[scale]=tuple(value.detach().clone() for value in (x,psm,affine,request))
            return callback
        def wrap(original,scale):
            def forward(module,confidence,B,valid,req_mask=None):
                if B!=1 or req_mask is None or not torch.equal(req_mask[:1],current_demand):raise AssertionError('Unexpected request scope')
                request=req_mask
                if name not in ('native_reference','zero_identity'):
                    request=req_mask.clone();request[:1]=chosen.to(request)
                return original(confidence,B,valid,request)
            return forward
        def capture_communication(scale):
            def callback(module,args):
                confidence,B,valid,request=args
                if B!=1 or scale in self.feedback_audit:raise AssertionError('Unexpected communication batch/count')
                self.feedback_audit[scale]=dict(confidence=tuple(v.detach().clone() for v in confidence),valid=tuple(v.detach().clone() for v in valid))
            return callback
        def capture_output(scale):
            def callback(module,args,output):
                if output[0].ndim!=4 or output[0].shape[:2]!=(n,1) or not torch.all(output[0][0]==1):raise AssertionError('Original ego preservation changed')
                self.masks[scale]=output[0].detach().clone()
            return callback
        def late_capture(module,args,output):
            content=args[0]
            if not content.get('_ego_flag',True):
                agent=str(content['cav_id_list'][0]);self.late_outputs[agent]={k:v.detach().clone() for k,v in output.items()}
        self.active=True
        try:
            handles.append(self.model.register_forward_hook(late_capture))
            for scale,module in enumerate(self.model.fusion_net):
                handles.append(module.register_forward_pre_hook(capture_input(scale)))
                communication=module.naive_communication
                handles.append(communication.register_forward_pre_hook(capture_communication(scale)))
                handles.append(communication.register_forward_hook(capture_output(scale)))
                if name!='native_reference':
                    originals.append((communication,communication.__dict__.get('forward'),'forward' in communication.__dict__))
                    communication.forward=MethodType(wrap(communication.forward,scale),communication)
            yield variant
            if set(self.masks)!={0,1,2} or set(self.inputs)!={0,1,2} or set(self.feedback_audit)!={0,1,2}:raise AssertionError('Incomplete3-scale input isolation audit')
            if len(self.late_outputs)!=len(batch)-1:raise AssertionError('Missing current late-output audit')
        finally:
            for module,old_method,owned in originals:
                if owned:module.forward=old_method
                else:del module.forward
            for handle in handles:handle.remove()
            self.active=False
