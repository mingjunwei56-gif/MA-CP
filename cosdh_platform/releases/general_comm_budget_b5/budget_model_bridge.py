"""B5 finite-service bridge: missing remote slots excluded, no stale substitution.
Existing B3 hooks and original selector are reused without modification.
"""
from collections import OrderedDict
import math
import numpy as np
import torch
import torch.nn.functional as F
from deadline_fusion import retain_agents
from interface import compact_candidates,numpy,tensor
from message_flow import CompleteMessageFlow
from model_bridge import ModelBridge,LateOnlyFlow,select_original_latents


class BudgetModelBridge(ModelBridge):
    def __init__(self,model,network,configuration):
        self.model=model;self.network=network;self.configuration=configuration
        self.phase='idle';self.is_ego=False;self.flows={};self.scene=None;self.frame=None
        self.max_requested_feature_difference=0.;self.used_counts=[]
        self.handles=[model.register_forward_pre_hook(self._before_model),model.register_forward_hook(self._after_model)]
        for scale,compressor in enumerate(model.naive_compressor_list):
            self.handles.append(compressor.encoder.register_forward_hook(
                lambda module,inputs,output,scale=scale:self._encoder(output,scale)))
            self.handles.append(model.fusion_net[scale].register_forward_pre_hook(
                lambda module,inputs,scale=scale:self._fusion(inputs,scale)))

        self.contexts={}
        self.late_counts=[]

    def capture_frame(self,batch,dataset,frame,scene):
        from opencood.tools import inference_utils
        if frame in self.contexts:raise ValueError('Duplicate frame context')
        if self.scene is not None and scene!=self.scene:raise ValueError('B5 pilot requires one scene')
        if scene!=self.scene:
            if self.network.summary()['submitted']!=self.network.summary()['delivered']:raise RuntimeError('Pending traffic at scene reset')
            self.flows={};self.scene=scene
        self.frame=frame;self.raw={};self.capture_inputs={};self.late_outputs={}
        self.phase='capture'
        try:reference=inference_utils.inference_late_fusion(batch,self.model,dataset)
        finally:self.phase='idle'
        ego=self.ego_ids[0];first=min(self.capture_inputs);_,psm,affine,req=self.capture_inputs[first]
        remote={str(key):(key,content) for key,content in batch.items() if key!='ego'}
        eligible={key for key,(original,c) in remote.items() if math.sqrt(c['transformation_matrix'][0][3]**2+c['transformation_matrix'][1][3]**2)<=dataset.params['comm_range']}
        wanted=self.ego_ids[1:]+[sender for sender in remote if sender in eligible and sender not in self.ego_ids[1:]]
        mask=numpy(req[0,0]).astype(bool)
        for sender in wanted:
            original,content=remote[sender]
            boxes,raw_logits=compact_candidates(self.late_outputs[sender],content,dataset)
            common=dict(receiver_pose={'lidar_pose':numpy(batch['ego']['lidar_pose'][0])},
                sender_pose_alignment={'lidar_pose':numpy(content['lidar_pose'][0]),'sender_to_receiver':numpy(content['transformation_matrix'])},
                late_detection_candidates={'decoded_boxes7':numpy(boxes),'raw_logits':numpy(raw_logits)})
            feature_link=sender in self.ego_ids[1:]
            if sender not in self.flows:
                klass=CompleteMessageFlow if feature_link else LateOnlyFlow
                self.flows[sender]=klass(self.network,scene=scene,sender=sender,receiver=ego,
                    session_config=self.configuration,
                    select_latents=lambda raw,demand,alignment,device=psm.device:select_original_latents(raw,demand,alignment,device))
            if feature_link:
                slot=self.ego_ids.index(sender)
                common.update(demand_feedback={'bitmap':np.packbits(mask.reshape(-1),bitorder='little'),'shape':np.asarray(mask.shape,dtype='<i4')},
                    supply_confidence_logits={'logits':numpy(psm[slot])},
                    request_alignment_context={'normalized_affine':numpy(affine[0,0,slot])},
                    raw_latents={s:a[slot] for s,a in self.raw.items()})
            self.flows[sender].capture(frame,common)
        self.contexts[frame]=dict(batch=batch,dataset=dataset,reference=reference,
            ego_ids=self.ego_ids.copy(),raw=self.raw,capture_inputs=self.capture_inputs,
            remote=remote,eligible=eligible,device=psm.device)

    def detect_frame(self,frame,deadline_ms):
        if self.network.now_ms!=deadline_ms:raise ValueError('Detection must run at its deadline')
        context=self.contexts[frame]
        batch=context['batch'];dataset=context['dataset'];reference=context['reference']
        self.frame=frame;self.ego_ids=context['ego_ids'];self.raw=context['raw']
        self.capture_inputs=context['capture_inputs'];remote=context['remote'];eligible=context['eligible']
        device=context['device']
        self.views={sender:flow.view_at_deadline(frame,deadline_ms) for sender,flow in self.flows.items() if frame in flow.frames}
        self.phase='replay'
        try:
            local=dict(batch['ego']);local['_ego_flag']=True
            outputs=OrderedDict(ego=self.model(local));contents=OrderedDict(ego=batch['ego'])
        finally:self.phase='idle'
        for sender in remote:
            if sender not in eligible:continue
            view=self.views[sender];late=view['late_candidates']
            available=late is not None and view['pose'] is not None
            self.late_counts.append(dict(frame=frame,sender=sender,used=available))
            if not available:continue
            original,content=remote[sender];received=dict(content)
            received['transformation_matrix']=tensor(view['pose']['sender_to_receiver'],content['transformation_matrix'])
            contents[original]=received
            boxes=torch.from_numpy(late['decoded_boxes7']).to(device)
            scores=torch.from_numpy(late['raw_logits']).to(device)
            outputs[original]=dict(reg_preds=boxes.unsqueeze(0),cls_preds=scores.reshape(1,1,1,-1))
        pred,score,gt=dataset.post_process(contents,outputs)
        del self.contexts[frame]
        return reference,dict(pred_box_tensor=pred,pred_score=score,gt_box_tensor=gt)


    def _fusion(self,inputs,scale):
        if not self.is_ego:return
        x,psm,record,affine,req,*rest=inputs
        if self.phase=='capture':
            if req is None:raise ValueError('Original point-density demand required')
            self.capture_inputs[scale]=(x.detach().clone(),psm.detach().clone(),affine.detach().clone(),req.detach().clone())
            return
        if self.phase!='replay':return
        logits=psm.clone();geometry=affine.clone();keep=[0]
        for slot,sender in enumerate(self.ego_ids[1:],1):
            view=self.views[sender]
            if scale not in view['features']:continue
            flow=self.flows[sender]
            arrays,receipt=flow.frames[self.frame]['received']['request_alignment_context']
            if receipt.completed_ms>self.network.now_ms:raise ValueError('Future alignment')
            logits[slot]=tensor(view['confidence']['logits'],psm)
            geometry[0,0,slot]=tensor(arrays['normalized_affine'],affine);keep.append(slot)
        from opencood.models.sub_modules.torch_transformation_utils import warp_affine_simple
        expected=self.capture_inputs[scale][0]
        desired=F.interpolate(req[0:1],size=x.shape[-2:],mode='nearest')
        before=warp_affine_simple(expected[keep],affine[0,0,keep],x.shape[-2:])*desired
        after=warp_affine_simple(x[keep],geometry[0,0,keep],x.shape[-2:])*desired
        error=float((before-after).abs().max())
        self.max_requested_feature_difference=max(self.max_requested_feature_difference,error)
        if not torch.allclose(before,after,atol=1e-5,rtol=1e-5):raise AssertionError(('Requested feature changed',scale,error))
        self.used_counts.append(dict(frame=self.frame,scale=scale,remote_agents=len(keep)-1,excluded_remote_agents=len(x)-len(keep)))
        return retain_agents((x,logits,record,geometry,req,*rest),keep)

