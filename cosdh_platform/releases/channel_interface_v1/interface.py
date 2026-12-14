"""Complete declared application interface, reliable serialization roundtrip.

No UDP/queue/loss/pose correction. Original model and postprocessor unchanged.
"""
from collections import OrderedDict
import math
import numpy as np
import torch
from incremental_codec import Receiver,encode,canonical,ACK,NACK,CacheBaseMismatch,checksum,route_id
from demand_incremental_transport import DemandIncrementalTransport
from wire import Ledger


def tensor(array,reference):return torch.from_numpy(array).to(device=reference.device,dtype=reference.dtype)
def numpy(value):return value.detach().cpu().contiguous().numpy()


class WireSession:
    def __init__(self,ledger):self.ledger=ledger;self.sender={};self.receiver=Receiver()

    def transmit(self,key,array):
        a=canonical(array);base=self.sender.get(key);version=base[0]+1 if base else 0
        message,stats=encode(key,a,version,base);scene,sender,receiver,scale=key
        packet=self.ledger.exchange('feature_update',sender,receiver,
            {'ci01':np.frombuffer(message,dtype=np.uint8)},scale=scale,version=version,base_version=base[0] if base else None)
        forced=False;failed=0;nack_bytes=0
        try:restored,ack=self.receiver.receive(key,packet['ci01'].tobytes())
        except CacheBaseMismatch as error:
            response=self.ledger.exchange('feature_nack',receiver,sender,{'nack':np.frombuffer(error.reply,dtype=np.uint8)},scale=scale,version=version)
            magic,route,requested,_=NACK.unpack(response['nack'].tobytes())
            if base is None or (magic,route,requested)!=(b'CN01',route_id(key),base[0]):raise ValueError('NACK mismatch')
            failed=len(message);nack_bytes=len(error.reply);forced=True
            message,stats=encode(key,a,version,None)
            packet=self.ledger.exchange('feature_refresh',sender,receiver,{'ci01':np.frombuffer(message,dtype=np.uint8)},scale=scale,version=version)
            restored,ack=self.receiver.receive(key,packet['ci01'].tobytes())
        response=self.ledger.exchange('feature_ack',receiver,sender,{'ack':np.frombuffer(ack,dtype=np.uint8)},scale=scale,version=version)
        if ACK.unpack(response['ack'].tobytes())!=(b'CA01',route_id(key),version,checksum(a)):raise ValueError('ACK mismatch')
        self.sender[key]=(version,a.copy())
        stats.update(ack_bytes=len(ack),nack_bytes=nack_bytes,failed_delta_bytes=failed,
                     total_application_bytes=len(message)+len(ack)+nack_bytes+failed,forced_refresh=forced,bitwise_equal=True)
        return restored,stats


def compact_candidates(prediction,content,dataset):
    """Sender-side threshold/decode/direction, no local NMS or global filtering.

    Retain raw logits so original beta/threshold logic is applied exactly once
    at receiver. reg_preds becomes decoded anchor-free Nx7, supported upstream.
    """
    from opencood.utils.common_utils import limit_period
    processor=dataset.post_processor
    if set(prediction)-{'cls_preds','reg_preds','dir_preds'}:raise ValueError('Unsupported detection head')
    logits=prediction['cls_preds'];reg=prediction['reg_preds']
    raw=logits.permute(0,2,3,1).reshape(1,-1)
    probabilities=torch.sigmoid(logits.permute(0,2,3,1))
    probabilities=probabilities.clone()
    probabilities[probabilities<dataset.confidence_threshold]=0.
    probabilities*=dataset.confidence_beta
    mask=probabilities.reshape(1,-1)>processor.params['target_args']['score_threshold']
    boxes=processor.delta_to_boxes3d(reg,content['anchor_box'])
    boxes=boxes[0][mask[0]].clone()
    if 'dir_preds' in prediction and len(boxes):
        args=processor.params['dir_args'];bins=args['num_bins'];offset=args['dir_offset']
        directions=prediction['dir_preds'].permute(0,2,3,1).contiguous().reshape(1,-1,bins)[mask]
        labels=torch.max(directions,dim=-1)[1];period=2*np.pi/bins
        boxes[...,6]=limit_period(boxes[...,6]-offset,0,period)+offset+period*labels.to(directions.dtype)
        boxes[...,6]=limit_period(boxes[...,6],.5,2*np.pi)
    return boxes,raw[0][mask[0]]


class CompleteInterface(DemandIncrementalTransport):
    def __init__(self,model,config_digest,checkpoint_digest):
        self.ledger=Ledger();self.control_done=set();self.handshakes=set()
        self.config_digest=config_digest;self.checkpoint_digest=checkpoint_digest
        super().__init__(model,session_factory=lambda:WireSession(self.ledger))

    def begin_frame(self,index,scene):
        self.ledger.begin(index,scene);self.control_done=set()
        super().begin_frame(index,scene)

    def before_fusion(self,inputs,scale):
        if not self.enabled or not self.is_ego:return
        x,psm,record,affine,req,*rest=inputs
        if req is None:raise ValueError('Point-density demand required')
        psm_received=psm.clone();affine_received=affine.clone();req_received=req.clone()
        for slot in range(1,len(self.ids)):
            sender=self.ids[slot];receiver=self.ids[0];route=(self.scene,sender,receiver)
            if route not in self.handshakes:
                configuration=(self.config_digest+'\n'+self.checkpoint_digest).encode('ascii')
                self.ledger.exchange('session_config',receiver,sender,{'config_and_weight_sha256':np.frombuffer(configuration,dtype=np.uint8)},
                    convention='Preprovisioned identical model/anchors/grid; CoSDH coordinate convention; no physical clock synchronization claimed')
                self.handshakes.add(route)
            key=(sender,receiver)
            if key not in self.control_done:
                mask=numpy(req[0,0]).astype(bool)
                packed=np.packbits(mask.reshape(-1),bitorder='little')
                feedback=self.ledger.exchange('demand_feedback',receiver,sender,{'bitmap':packed,'shape':np.asarray(mask.shape,dtype='<i4')})
                restored=np.unpackbits(feedback['bitmap'],bitorder='little')[:mask.size].reshape(mask.shape)
                req_received[0,0]=tensor(restored,req)
                received=self.ledger.exchange('supply_confidence_logits',sender,receiver,{'logits':numpy(psm[slot])},
                    semantics='Original per-anchor FP32 logits; required before warp/sigmoid/max for exact compatibility')
                psm_received[slot]=tensor(received['logits'],psm)
                # Receiver-local relative alignment context needed by sender request
                # mapping. Serializing it explicitly avoids uncharged ideal geometry.
                geometry=self.ledger.exchange('request_alignment_context',receiver,sender,{'normalized_affine':numpy(affine[0,0,slot])},
                    semantics='Supplied by localization; normalized grid-sampling transform, same for all scales')
                self.control_done.add(key)
                self._control_cache=getattr(self,'_control_cache',{})
                self._control_cache[key]=(restored,received['logits'],geometry['normalized_affine'])
            bitmap,logits,geometry=self._control_cache[key]
            req_received[0,0]=tensor(bitmap,req)
            psm_received[slot]=tensor(logits,psm)
            affine_received[0,0,slot]=tensor(geometry,affine)
        return super().before_fusion((x,psm_received,record,affine_received,req_received,*rest),scale)

    def infer(self,batch,model,dataset):
        contents=OrderedDict((key,dict(value)) for key,value in batch.items())
        ego_id=str(contents['ego']['cav_id_list'][0]);allowed=set(map(str,contents['ego']['cav_id_list']))
        # Range selection uses the same estimated input transform as upstream;
        # no GT or clean-transform oracle. Localization quality remains ideal.
        in_range={key for key,c in contents.items() if math.sqrt(c['transformation_matrix'][0][3]**2+c['transformation_matrix'][1][3]**2)<=dataset.params['comm_range']}
        for key in contents:
            if key=='ego' or (str(key) not in allowed and key not in in_range):continue
            c=contents[key]
            ego_pose=self.ledger.exchange('receiver_pose',ego_id,key,{'lidar_pose':numpy(contents['ego']['lidar_pose'][0])})
            pose=self.ledger.exchange('sender_pose_alignment',key,ego_id,
                {'lidar_pose':numpy(c['lidar_pose'][0]),'sender_to_receiver':numpy(c['transformation_matrix'])},
                semantics='Estimated localization input; acquisition/estimation not simulated')
            c['transformation_matrix']=tensor(pose['sender_to_receiver'],c['transformation_matrix'])
            # Pose values are receiver context; relative matrix is consumed by
            # original late projection. Grid alignment is separately declared.
        outputs=OrderedDict()
        for key,c in contents.items():
            c['_ego_flag']=key=='ego';prediction=model(c)
            if key!='ego' and key in in_range:
                boxes,logits=compact_candidates(prediction,c,dataset)
                restored=self.ledger.exchange('late_detection_candidates',key,ego_id,
                    {'decoded_boxes7':numpy(boxes),'raw_logits':numpy(logits)},
                    semantics='Pre-NMS local candidates; yaw corrected at sender; original receiver beta/threshold/global NMS retained')
                prediction={'reg_preds':tensor(restored['decoded_boxes7'],boxes).unsqueeze(0),
                            'cls_preds':tensor(restored['raw_logits'],logits).reshape(1,1,1,-1)}
            outputs[key]=prediction
        pred,score,gt=dataset.post_process(contents,outputs)
        return dict(pred_box_tensor=pred,pred_score=score,gt_box_tensor=gt)
