"""Recovery flow model adapter; real GPU inference validation remains pending."""
import math
import numpy as np
from interface import compact_candidates,numpy
from model_bridge import select_original_latents
from budget_model_bridge import BudgetModelBridge
from reliable_flow import ReliableFlow


class ReliableLateFlow(ReliableFlow):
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


class ReliableModelBridge(BudgetModelBridge):
    def __init__(self,model,network,configuration,*,retry_timeout_ms,max_attempts,max_queue=8):
        super().__init__(model,network,configuration)
        self.retry_timeout_ms=retry_timeout_ms;self.max_attempts=max_attempts;self.max_queue=max_queue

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
                klass=ReliableFlow if feature_link else ReliableLateFlow
                self.flows[sender]=klass(self.network,scene=scene,sender=sender,receiver=ego,
                    session_config=self.configuration,retry_timeout_ms=self.retry_timeout_ms,max_attempts=self.max_attempts,max_queue=self.max_queue,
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

