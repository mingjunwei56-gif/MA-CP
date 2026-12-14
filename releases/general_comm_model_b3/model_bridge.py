"""Actual CoSDH source/replay bridge; unlimited logical-service audit only.

Capture local source arrays in an unchanged forward pass, then run the full
message graph, and replay ego inference using RECEIVED feature/control arrays.
No finite-budget frame orchestrator or AP claim is implemented here.
"""
from collections import OrderedDict
import math
import numpy as np
import torch
import torch.nn.functional as F
from demand_incremental_transport import required_latent_mask
from deadline_fusion import retain_agents
from interface import compact_candidates,numpy,tensor
from message_flow import CompleteMessageFlow


def select_original_latents(raw,demand,alignment,device):
    shape=tuple(int(x) for x in demand['shape'])
    bitmap=np.unpackbits(demand['bitmap'],bitorder='little')[:int(np.prod(shape))].reshape(shape).copy()
    affine=torch.from_numpy(alignment['normalized_affine'].copy()).to(device)
    request=torch.from_numpy(bitmap).to(device=device,dtype=torch.float32)[None,None]
    selected={}
    for scale,a in raw.items():
        desired=F.interpolate(request,size=a.shape[-2:],mode='nearest')
        mask=required_latent_mask(desired,affine[None],a.shape[-2:],radius=2)
        selected[scale]=np.where(mask[0].cpu().numpy(),a,np.float16(0)).astype(np.float16)
    return selected


class LateOnlyFlow(CompleteMessageFlow):
    """In-range remote detection supplier outside ego feature candidate list."""
    def capture(self,frame,bundle):
        from message_flow import freeze
        if frame in self.frames:raise ValueError('Duplicate frame')
        source={k:freeze(v) for k,v in bundle.items()}
        self.frames[frame]=dict(captured_ms=self.network.now_ms,source=source,received={},selection_ms=None)
        def record(kind,arrays,receipt):self.frames[frame]['received'][kind]=(arrays,receipt)
        def pose_ready(arrays,receipt):
            record('sender_pose_alignment',arrays,receipt)
            self._send('late_detection_candidates',self.sender,self.receiver,frame,source['late_detection_candidates'],
                       lambda a,r:record('late_detection_candidates',a,r),[receipt.message_id])
        def receiver_ready(arrays,receipt):
            record('receiver_pose',arrays,receipt)
            self._send('sender_pose_alignment',self.sender,self.receiver,frame,source['sender_pose_alignment'],pose_ready,[receipt.message_id])
        self._send('receiver_pose',self.receiver,self.sender,frame,source['receiver_pose'],receiver_ready)


class ModelBridge:
    def __init__(self,model,network,configuration):
        if network.rate_mbps is not None:raise ValueError('This audit supports unlimited logical service only')
        self.model=model;self.network=network;self.configuration=configuration
        self.phase='idle';self.is_ego=False;self.flows={};self.scene=None;self.frame=None
        self.max_requested_feature_difference=0.;self.used_counts=[]
        self.handles=[model.register_forward_pre_hook(self._before_model),model.register_forward_hook(self._after_model)]
        for scale,compressor in enumerate(model.naive_compressor_list):
            self.handles.append(compressor.encoder.register_forward_hook(
                lambda module,inputs,output,scale=scale:self._encoder(output,scale)))
            self.handles.append(model.fusion_net[scale].register_forward_pre_hook(
                lambda module,inputs,scale=scale:self._fusion(inputs,scale)))

    def _before_model(self,module,inputs):
        content=inputs[0];self.is_ego=bool(content.get('_ego_flag',True));self.ids=list(map(str,content['cav_id_list']))
        if self.phase=='capture' and self.is_ego:self.ego_ids=self.ids.copy()

    def _after_model(self,module,inputs,output):
        if self.phase=='capture' and not self.is_ego:
            self.late_outputs[self.ids[0]]={k:v.detach().clone() for k,v in output.items()}

    def _encoder(self,output,scale):
        if not self.is_ego:return
        if self.phase=='capture':self.raw[scale]=numpy(output.to(torch.float16)).copy();return
        if self.phase!='replay':return
        restored=output.clone()
        for slot,sender in enumerate(self.ego_ids[1:],1):
            value=self.views[sender]['features'].get(scale)
            restored[slot]=tensor(value['array'],output) if value is not None else 0
        return restored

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
        before=warp_affine_simple(expected,affine[0,0,:len(x)],x.shape[-2:])*desired
        after=warp_affine_simple(x,geometry[0,0,:len(x)],x.shape[-2:])*desired
        error=float((before-after).abs().max())
        self.max_requested_feature_difference=max(self.max_requested_feature_difference,error)
        if not torch.allclose(before,after,atol=1e-5,rtol=1e-5):raise AssertionError(('Requested feature changed',scale,error))
        self.used_counts.append(dict(frame=self.frame,scale=scale,remote_agents=len(keep)-1))
        return retain_agents((x,logits,record,geometry,req,*rest),keep)

    def infer(self,batch,dataset,frame,scene):
        from opencood.tools import inference_utils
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
                    select_latents=lambda raw,demand,alignment:select_original_latents(raw,demand,alignment,psm.device))
            if feature_link:
                slot=self.ego_ids.index(sender)
                common.update(demand_feedback={'bitmap':np.packbits(mask.reshape(-1),bitorder='little'),'shape':np.asarray(mask.shape,dtype='<i4')},
                    supply_confidence_logits={'logits':numpy(psm[slot])},
                    request_alignment_context={'normalized_affine':numpy(affine[0,0,slot])},
                    raw_latents={s:a[slot] for s,a in self.raw.items()})
            self.flows[sender].capture(frame,common)
        self.network.advance_to(self.network.now_ms)
        self.views={sender:flow.view_at_deadline(frame,self.network.now_ms) for sender,flow in self.flows.items() if frame in flow.frames}
        for sender in self.ego_ids[1:]:
            if len(self.views[sender]['features'])!=len(self.raw):raise AssertionError('Incomplete unlimited delivery')
        self.phase='replay'
        try:
            local=dict(batch['ego']);local['_ego_flag']=True
            outputs=OrderedDict(ego=self.model(local));contents=OrderedDict(ego=batch['ego'])
        finally:self.phase='idle'
        for sender in remote:
            if sender not in eligible:continue
            view=self.views[sender];late=view['late_candidates']
            if late is None or view['pose'] is None:raise AssertionError('Missing unlimited late input')
            original,content=remote[sender];received=dict(content)
            received['transformation_matrix']=tensor(view['pose']['sender_to_receiver'],content['transformation_matrix'])
            contents[original]=received
            boxes=torch.from_numpy(late['decoded_boxes7']).to(psm.device)
            scores=torch.from_numpy(late['raw_logits']).to(psm.device)
            outputs[original]=dict(reg_preds=boxes.unsqueeze(0),cls_preds=scores.reshape(1,1,1,-1))
        pred,score,gt=dataset.post_process(contents,outputs)
        return reference,dict(pred_box_tensor=pred,pred_score=score,gt_box_tensor=gt)

    def close(self):
        for handle in self.handles:handle.remove()
