"""ACK-causal asynchronous CI01 link for demand-ready immutable snapshots.

One outstanding feature update per directed route/scale, FIFO snapshots, no
supersession/loss/retry. Full demand/pose/confidence/late orchestration is NOT
implemented here. Caller supplies snapshots only after required inputs arrive.
"""
from collections import deque
import numpy as np
from incremental_codec import Receiver,encode as encode_feature,canonical,ACK,checksum,route_id
from wire import encode,decode


class AsyncFeatureLink:
    def __init__(self,network,key):
        if len(key)!=4 or str(key[1])==str(key[2]):raise ValueError('Directed scene/sender/receiver/scale key required')
        self.network=network;self.key=key;self._base=None;self._receiver=Receiver()
        self._queue=deque();self._pending=None;self._version=0;self._frames=set()
        self.encodings=[];self.deliveries={};self.acknowledgements=[]

    @property
    def confirmed_version(self):return self._base[0] if self._base is not None else None

    def enqueue_ready_snapshot(self,array,*,frame,captured_ms):
        if frame in self._frames:raise ValueError('Duplicate frame on same route')
        if not np.isfinite(captured_ms) or not 0<=captured_ms<=self.network.now_ms:
            raise ValueError('Captured time must be available in current logical past')
        snapshot=canonical(array).copy()
        self._frames.add(frame)
        self._queue.append(dict(frame=frame,captured_ms=float(captured_ms),
                                inputs_ready_ms=self.network.now_ms,snapshot=snapshot))
        self._pump()

    def _pump(self):
        if self._pending is not None or not self._queue:return
        item=self._queue.popleft();snapshot=item['snapshot'];version=self._version;self._version+=1
        base_version=self.confirmed_version
        # Encode now, not at frame capture and not against a future receiver state.
        message,stats=encode_feature(self.key,snapshot,version,self._base)
        metadata=dict(protocol='async-feature-v1',kind='feature_update',scene=str(self.key[0]),
            sender=str(self.key[1]),receiver=str(self.key[2]),scale=int(self.key[3]),frame=item['frame'],
            captured_ms=item['captured_ms'],clock_domain='logical_ms',version=version,
            base_version=base_version,encoded_ms=self.network.now_ms)
        packet=encode(metadata,{'ci01':np.frombuffer(message,dtype=np.uint8)})
        self._pending=dict(**item,version=version,base_version=base_version)
        record=dict(frame=item['frame'],version=version,base_version=base_version,
            captured_ms=item['captured_ms'],inputs_ready_ms=item['inputs_ready_ms'],
            encoded_ms=self.network.now_ms,mode=stats['mode'],ci01_bytes=len(message))
        self.encodings.append(record)
        message_id=self.network.submit(kind='feature_update',sender=self.key[1],receiver=self.key[2],
            frame=item['frame'],payload=packet,generated_ms=self.network.now_ms,
            on_delivery=self._receive_feature)
        self._pending['message_id']=message_id;record['message_id']=message_id

    def _receive_feature(self,receipt):
        metadata,arrays=decode(receipt.payload)
        pending=self._pending
        if pending is None or receipt.message_id!=pending['message_id']:raise ValueError('Unexpected feature receipt')
        expected=(str(self.key[0]),str(self.key[1]),str(self.key[2]),int(self.key[3]),pending['frame'],pending['version'])
        actual=tuple(metadata[k] for k in ('scene','sender','receiver','scale','frame','version'))
        if actual!=expected:raise ValueError('Feature routing/version mismatch')
        restored,ack=self._receiver.receive(self.key,arrays['ci01'].tobytes())
        # Receiver state changes on actual delivery, not on source submit/encode.
        self.deliveries[pending['frame']]=dict(array=restored.copy(),version=pending['version'],
            captured_ms=metadata['captured_ms'],completed_ms=receipt.completed_ms)
        response=dict(protocol='async-feature-v1',kind='feature_ack',scene=str(self.key[0]),
            sender=str(self.key[2]),receiver=str(self.key[1]),scale=int(self.key[3]),
            frame=pending['frame'],version=pending['version'],clock_domain='logical_ms')
        packet=encode(response,{'ack':np.frombuffer(ack,dtype=np.uint8)})
        self.network.submit(kind='feature_ack',sender=self.key[2],receiver=self.key[1],frame=pending['frame'],
            payload=packet,generated_ms=self.network.now_ms,dependencies=[receipt.message_id],
            on_delivery=self._receive_ack)

    def _receive_ack(self,receipt):
        metadata,arrays=decode(receipt.payload);pending=self._pending
        if pending is None:raise ValueError('ACK without outstanding update')
        if (metadata['scene'],metadata['sender'],metadata['receiver'],metadata['scale'],metadata['frame'],metadata['version'])!=(
                str(self.key[0]),str(self.key[2]),str(self.key[1]),int(self.key[3]),pending['frame'],pending['version']):
            raise ValueError('ACK route mismatch')
        expected=(b'CA01',route_id(self.key),pending['version'],checksum(pending['snapshot']))
        if ACK.unpack(arrays['ack'].tobytes())!=expected:raise ValueError('ACK verification failure')
        self._base=(pending['version'],pending['snapshot'].copy())
        self.acknowledgements.append(dict(frame=pending['frame'],version=pending['version'],
            ack_completed_ms=receipt.completed_ms,ack_message_id=receipt.message_id))
        self._pending=None
        self._pump()

    def available_for_frame(self,frame,*,deadline_ms):
        if not np.isfinite(deadline_ms) or deadline_ms>self.network.now_ms:raise ValueError('Advance to deadline first')
        result=self.deliveries.get(frame)
        if result is None or result['completed_ms']>deadline_ms:return None
        return dict(array=result['array'].copy(),version=result['version'],
                    captured_ms=result['captured_ms'],completed_ms=result['completed_ms'])

    def summary(self):
        return dict(ready_snapshots=len(self._frames),encoded_updates=len(self.encodings),
            received_updates=len(self.deliveries),acknowledged_updates=len(self.acknowledgements),
            confirmed_version=self.confirmed_version,pending_snapshots=len(self._queue),
            outstanding_update=self._pending is not None,
            scope='One feature route/scale only. Actual ACK-gated encoding of demand-ready snapshots; reliable FIFO without supersession. No full control-message orchestration or detector AP.')
