"""Pose-error interface pilot: original clean link membership retained."""
from collections import OrderedDict
import math
import numpy as np
import torch
from interface import compact_candidates,numpy,tensor
from message_flow import CompleteMessageFlow
from model_bridge import LateOnlyFlow,select_original_latents
from budget_model_bridge import BudgetModelBridge


class PoseModelBridge(BudgetModelBridge):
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
        eligible={key for key,(original,c) in remote.items() if math.sqrt(c['transformation_matrix_clean'][0][3]**2+c['transformation_matrix_clean'][1][3]**2)<=dataset.params['comm_range']}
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

