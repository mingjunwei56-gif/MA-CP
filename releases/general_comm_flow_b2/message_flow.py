"""One directed feature-link full control/data flow on the shared event network.

Source tensors are captured locally. Only received control arrays are used to
prepare masked snapshots. Selector is supplied by caller, never precomputed CI01.
No detector integration, loss/retry/expiry/drop or new scheduling policy.
"""
import numpy as np
from wire import encode,decode
from async_feature_link import AsyncFeatureLink


def freeze(arrays):
    result={}
    for key,value in arrays.items():
        a=np.asarray(value).copy();a.flags.writeable=False;result[key]=a
    return result


class BoundNetwork:
    """Attach actually received controls/base ACK to the existing B1 sender."""
    def __init__(self,flow):self.flow=flow;self.ack_ids={}

    @property
    def now_ms(self):return self.flow.network.now_ms

    def submit(self,**kwargs):
        kind=kwargs['kind'];meta,_=decode(kwargs['payload'])
        deps=list(kwargs.get('dependencies',()))
        if kind=='feature_update':
            state=self.flow.frames[meta['frame']]
            deps+=state['feature_dependencies']
            if meta['base_version'] is not None:
                ack=self.ack_ids[(meta['scale'],meta['base_version'])]
                if ack not in self.flow.network.receipts:raise ValueError('Base ACK not actually received')
                deps.append(ack)
        kwargs['dependencies']=tuple(dict.fromkeys(deps))
        message_id=self.flow.network.submit(**kwargs)
        if kind=='feature_ack':self.ack_ids[(meta['scale'],meta['version'])]=message_id
        return message_id


class CompleteMessageFlow:
    def __init__(self,network,*,scene,sender,receiver,session_config,select_latents):
        if str(sender)==str(receiver) or not callable(select_latents):raise ValueError('Directed route and explicit selector required')
        self.network=network;self.scene=str(scene);self.sender=str(sender);self.receiver=str(receiver)
        self.session_config=freeze(session_config);self.select_latents=select_latents
        self.frames={};self.links={};self.bound=BoundNetwork(self)
        self._session_pending=False;self._session_id=None;self._session_waiters=[]
        self.controls=[]

    def _send(self,kind,sender,receiver,frame,arrays,callback,dependencies=()):
        metadata=dict(protocol='async-control-v1',kind=kind,scene=self.scene,sender=sender,receiver=receiver,
            frame=frame,captured_ms=self.frames[frame]['captured_ms'],clock_domain='logical_ms')
        payload=encode(metadata,arrays)
        def received(receipt):
            meta,restored=decode(receipt.payload)
            if meta!=metadata:raise ValueError('Control metadata mismatch')
            self.controls.append(dict(kind=kind,frame=frame,message_id=receipt.message_id,completed_ms=receipt.completed_ms))
            callback(restored,receipt)
        return self.network.submit(kind=kind,sender=sender,receiver=receiver,frame=frame,payload=payload,
            generated_ms=self.network.now_ms,dependencies=dependencies,on_delivery=received)

    def capture(self,frame,bundle):
        if frame in self.frames:raise ValueError('Duplicate captured frame')
        required={'receiver_pose','sender_pose_alignment','demand_feedback','supply_confidence_logits',
                  'request_alignment_context','late_detection_candidates','raw_latents'}
        if set(bundle)!=required:raise ValueError('Explicit complete source bundle required')
        source={k:freeze(v) for k,v in bundle.items()}
        self.frames[frame]=dict(captured_ms=self.network.now_ms,source=source,received={},selection_ms=None)
        def receiver_pose_ready(arrays,receipt):
            state=self.frames[frame];state['received']['receiver_pose']=(arrays,receipt)
            self._send('sender_pose_alignment',self.sender,self.receiver,frame,source['sender_pose_alignment'],
                       lambda a,r:self._sender_pose_ready(frame,a,r),[receipt.message_id])
        self._send('receiver_pose',self.receiver,self.sender,frame,source['receiver_pose'],receiver_pose_ready)

    def _sender_pose_ready(self,frame,arrays,receipt):
        self.frames[frame]['received']['sender_pose_alignment']=(arrays,receipt)
        if self._session_id is not None:
            self._after_session(frame);return
        self._session_waiters.append(frame)
        if self._session_pending:return
        self._session_pending=True
        def session_ready(arrays,receipt):
            self._session_id=receipt.message_id
            waiting=self._session_waiters;self._session_waiters=[]
            for frame_id in waiting:self._after_session(frame_id)
        self._send('session_config',self.receiver,self.sender,frame,self.session_config,session_ready,[receipt.message_id])

    def _after_session(self,frame):
        state=self.frames[frame];source=state['source'];pose_id=state['received']['sender_pose_alignment'][1].message_id
        deps=[pose_id,self._session_id]
        def record(kind,arrays,receipt):
            state['received'][kind]=(arrays,receipt)
            if kind in ('demand_feedback','request_alignment_context'):self._prepare_features(frame)
        for kind,sender,receiver in (
            ('demand_feedback',self.receiver,self.sender),
            ('supply_confidence_logits',self.sender,self.receiver),
            ('request_alignment_context',self.receiver,self.sender),
            ('late_detection_candidates',self.sender,self.receiver)):
            self._send(kind,sender,receiver,frame,source[kind],
                       lambda a,r,kind=kind:record(kind,a,r),deps)

    def _prepare_features(self,frame):
        state=self.frames[frame];received=state['received']
        if state['selection_ms'] is not None or not all(k in received for k in ('demand_feedback','request_alignment_context')):return
        # Receiver-provided request and grid mapping must cross the carrier first.
        selected=self.select_latents(state['source']['raw_latents'],received['demand_feedback'][0],received['request_alignment_context'][0])
        if set(selected)!=set(state['source']['raw_latents']):raise ValueError('Selector must supply every scale explicitly')
        state['selection_ms']=self.network.now_ms
        state['feature_dependencies']=[received[k][1].message_id for k in ('demand_feedback','request_alignment_context')]+[self._session_id]
        for scale,array in sorted(selected.items()):
            if scale not in self.links:
                self.links[scale]=AsyncFeatureLink(self.bound,(self.scene,self.sender,self.receiver,int(scale)))
            self.links[scale].enqueue_ready_snapshot(array,frame=frame,captured_ms=state['captured_ms'])

    def view_at_deadline(self,frame,deadline_ms):
        if not np.isfinite(deadline_ms) or deadline_ms>self.network.now_ms:raise ValueError('Advance network to deadline first')
        state=self.frames[frame]
        def ready(kind):
            value=state['received'].get(kind)
            return value[0] if value is not None and value[1].completed_ms<=deadline_ms else None
        pose=ready('sender_pose_alignment');confidence=ready('supply_confidence_logits')
        features={}
        if pose is not None and confidence is not None:
            for scale,link in self.links.items():
                item=link.available_for_frame(frame,deadline_ms=deadline_ms)
                if item is not None:features[scale]=item
        late=ready('late_detection_candidates') if pose is not None else None
        return dict(frame=frame,deadline_ms=deadline_ms,pose=pose,confidence=confidence,
                    features=features,late_candidates=late)

    def summary(self):
        return dict(captured_frames=len(self.frames),selected_frames=sum(s['selection_ms'] is not None for s in self.frames.values()),
                    received_control_messages=len(self.controls),scales={str(k):link.summary() for k,link in self.links.items()},
                    scope='Full control/data dependency skeleton for one directed route, explicit caller selector; no detector AP or physical-channel claim.')
