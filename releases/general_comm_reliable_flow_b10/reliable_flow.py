"""Complete control/data flow with bounded recovery and explicit degraded states."""
import hashlib
import math
import numpy as np
from wire import encode,decode
from message_flow import CompleteMessageFlow
from recovery_link import RecoveryLink


class FeatureNetwork:
    def __init__(self,flow):self.flow=flow
    @property
    def now_ms(self):return self.flow.network.now_ms
    def call_at(self,*args):return self.flow.network.call_at(*args)
    def submit(self,**kwargs):
        if kwargs['kind']=='feature_update':
            deps=list(kwargs.get('dependencies',()))
            deps+=self.flow.frames[kwargs['frame']]['feature_dependencies']
            kwargs['dependencies']=tuple(dict.fromkeys(deps))
        return self.flow.network.submit(**kwargs)


class FeatureRoute(RecoveryLink):
    def available_for_frame(self,frame,*,deadline_ms):
        if deadline_ms>self.network.now_ms:raise ValueError('Future deadline')
        item=self.deliveries.get(frame)
        return None if item is None or item['completed_ms']>deadline_ms else dict(item)


class ReliableFlow(CompleteMessageFlow):
    def __init__(self,network,*,retry_timeout_ms,max_attempts,max_queue=8,**kwargs):
        super().__init__(network,**kwargs)
        if not math.isfinite(retry_timeout_ms) or retry_timeout_ms<=0:raise ValueError('Positive timeout required')
        if not isinstance(max_attempts,int) or max_attempts<1:raise ValueError('Positive integer max attempts')
        self.retry_timeout_ms=retry_timeout_ms;self.max_attempts=max_attempts;self.max_queue=max_queue
        self.control_transfers=[];self.failures=[];self.feature_network=FeatureNetwork(self)
        self.session_failed=False

    def _send(self,kind,sender,receiver,frame,arrays,callback,dependencies=()):
        meta=dict(protocol='reliable-control-v1',kind=kind,scene=self.scene,sender=sender,
            receiver=receiver,frame=frame,transfer=len(self.control_transfers))
        payload=encode(meta,arrays);digest=hashlib.sha256(payload).hexdigest()
        state=dict(kind=kind,frame=frame,attempts=0,received=False,confirmed=False,failed=False)
        self.control_transfers.append(state)
        def feedback(receipt):
            m,a=decode(receipt.payload)
            if m!={'kind':'control_ack','digest':digest,'transfer':meta['transfer']} or a:
                raise ValueError('Control ACK mismatch')
            if not state['failed']:state['confirmed']=True
        def received(receipt):
            actual,restored=decode(receipt.payload)
            if actual!=meta:raise ValueError('Control metadata mismatch')
            self.network.submit(kind='control_ack',sender=receiver,receiver=sender,frame=frame,
                payload=encode({'kind':'control_ack','digest':digest,'transfer':meta['transfer']},{}),
                generated_ms=self.network.now_ms,dependencies=[receipt.message_id],on_delivery=feedback)
            if state['received'] or state['failed']:return
            state['received']=True
            self.controls.append(dict(kind=kind,frame=frame,message_id=receipt.message_id,completed_ms=receipt.completed_ms))
            callback(restored,receipt)
        def attempt():
            if state['confirmed'] or state['failed']:return
            if state['attempts']>=self.max_attempts:
                state['failed']=True
                self.failures.append(dict(kind=kind,frame=frame,reason='control_retry_exhausted',time_ms=self.network.now_ms))
                if kind=='session_config' and not state['received']:
                    self.session_failed=True;self._session_pending=False;self._session_waiters=[]
                return
            state['attempts']+=1
            mid=self.network.submit(kind=kind,sender=sender,receiver=receiver,frame=frame,
                payload=payload,generated_ms=self.network.now_ms,dependencies=dependencies,on_delivery=received)
            self.network.call_at(self.network.now_ms+self.retry_timeout_ms,attempt)
            return mid
        return attempt()

    def _sender_pose_ready(self,frame,arrays,receipt):
        if self.session_failed:
            self.failures.append(dict(kind='session_config',frame=frame,reason='session_failed_no_implicit_reset',time_ms=self.network.now_ms))
            return
        return super()._sender_pose_ready(frame,arrays,receipt)

    def _prepare_features(self,frame):
        state=self.frames[frame];received=state['received']
        if state['selection_ms'] is not None or not all(k in received for k in ('demand_feedback','request_alignment_context')):return
        selected=self.select_latents(state['source']['raw_latents'],received['demand_feedback'][0],received['request_alignment_context'][0])
        if set(selected)!=set(state['source']['raw_latents']):raise ValueError('Missing scale')
        state['selection_ms']=self.network.now_ms
        state['feature_dependencies']=[received[k][1].message_id for k in ('demand_feedback','request_alignment_context')]+[self._session_id]
        for scale,array in sorted(selected.items()):
            if scale not in self.links:
                self.links[scale]=FeatureRoute(self.feature_network,(self.scene,self.sender,self.receiver,int(scale)),
                    retry_timeout_ms=self.retry_timeout_ms,max_attempts=self.max_attempts,max_queue=self.max_queue)
            try:self.links[scale].enqueue(array,frame=frame)
            except (RuntimeError,BufferError) as error:
                self.failures.append(dict(kind='feature_update',scale=scale,frame=frame,reason=str(error),time_ms=self.network.now_ms))

    def summary(self):
        result=super().summary()
        result.update(control_transfers=self.control_transfers,failures=self.failures,session_failed=self.session_failed,
            scope='Full declared feature/control dependency flow with bounded retries and explicit degradation. Feature ACK/NACK and added control ACK are charged jobs. Current-frame availability uses original deadline. Terminal feature/session failures require explicit new session; no invisible tensor fallback. Model execution integration not GPU-validated.')
        return result
