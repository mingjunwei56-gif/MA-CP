"""Bounded asynchronous CI01 recovery using existing byte-oriented endpoints.

Feature data and ACK/NACK cross the explicit network. This component does not
make other application control messages reliable or change detector deadlines.
"""
from collections import deque, OrderedDict
import hashlib
import math
from incremental_codec import canonical, ACK, NACK
from reliable_incremental import Sender, ReceiverEndpoint


class RecoveryLink:
    def __init__(self,network,key,*,retry_timeout_ms,max_attempts,max_queue=8):
        if not math.isfinite(retry_timeout_ms) or retry_timeout_ms<=0:raise ValueError('Positive timeout required')
        if max_attempts<1 or max_queue<1:raise ValueError('Positive bounds required')
        self.network=network;self.key=key;self.timeout=retry_timeout_ms
        self.max_attempts=max_attempts;self.max_queue=max_queue
        self.sender=Sender(key,retry_timeout_ms/1000);self.receiver=ReceiverEndpoint(key)
        self.queue=deque();self.current=None;self.failed=None;self.last_ack=None
        self.feedback_history=OrderedDict();self.deliveries={};self.events=[]
        self._token=0;self._frames=set()

    def enqueue(self,array,*,frame):
        if self.failed is not None:raise RuntimeError('Route failed; explicit new session required')
        if frame in self._frames:raise ValueError('Duplicate frame')
        if len(self.queue)>=self.max_queue:raise BufferError('Bounded snapshot queue full')
        a=canonical(array).copy();self.queue.append((frame,a));self._frames.add(frame);self._pump()

    def _pump(self):
        if self.current is not None or self.failed is not None or not self.queue:return
        frame,a=self.queue.popleft();self.sender.prepare(a)
        self.current=dict(frame=frame,version=self.sender.pending[0],attempts=0)
        self._send()

    def _send(self):
        c=self.current
        if c['attempts']>=self.max_attempts:
            self.failed=dict(reason='retry_exhausted',frame=c['frame'],version=c['version'],
                attempts=c['attempts'],time_ms=self.network.now_ms)
            self.events.append(dict(kind='failure',**self.failed));self._token+=1
            return
        payload=self.sender.poll(self.network.now_ms/1000)
        if payload is None:
            # Seconds-to-ms conversion can put an exact timer boundary a float
            # below Sender's timeout. Wait one representable tick, never early.
            token=self._token
            due=math.nextafter(max(self.network.now_ms,
                (self.sender.last_send+self.sender.timeout)*1000),math.inf)
            def boundary():
                if self.current is not None and self.failed is None and token==self._token:self._send()
            self.network.call_at(due,boundary)
            return
        c['attempts']+=1;self._token+=1;token=self._token
        deps=() if self.last_ack is None else (self.last_ack,)
        mid=self.network.submit(kind='feature_update',sender=self.key[1],receiver=self.key[2],
            frame=c['frame'],payload=payload,generated_ms=self.network.now_ms,
            dependencies=deps,on_delivery=self._receive_data)
        self.events.append(dict(kind='attempt',message_id=mid,frame=c['frame'],version=c['version'],
            attempt=c['attempts'],bytes=len(payload),time_ms=self.network.now_ms))
        def timeout():
            if self.current is not None and self.failed is None and token==self._token:self._send()
        self.network.call_at(self.network.now_ms+self.timeout,timeout)

    def _receive_data(self,receipt):
        digest=hashlib.sha256(receipt.payload).digest()
        if digest in self.feedback_history:
            reply=self.feedback_history[digest];restored=None
            self.events.append(dict(kind='duplicate',message_id=receipt.message_id,time_ms=self.network.now_ms))
        else:
            restored,reply=self.receiver.receive(receipt.payload)
            if len(reply)==ACK.size:
                self.feedback_history[digest]=reply
                if len(self.feedback_history)>64:self.feedback_history.popitem(last=False)
        if restored is not None:
            self.deliveries[receipt.frame]=dict(array=restored.copy(),completed_ms=receipt.completed_ms)
        self.network.submit(kind='feature_ack' if len(reply)==ACK.size else 'feature_nack',
            sender=self.key[2],receiver=self.key[1],frame=receipt.frame,payload=reply,
            generated_ms=self.network.now_ms,dependencies=[receipt.message_id],on_delivery=self._receive_feedback)

    def _receive_feedback(self,receipt):
        if self.failed is not None or self.current is None:return
        if self.sender.feedback(receipt.payload):
            self.last_ack=receipt.message_id;self._token+=1
            self.events.append(dict(kind='confirmed',frame=self.current['frame'],time_ms=self.network.now_ms))
            self.current=None;self._pump()
        elif len(receipt.payload)==NACK.size and self.sender.last_send is None:
            # Existing Sender validates NACK route/base and prepares full refresh.
            self.events.append(dict(kind='full_refresh',frame=self.current['frame'],time_ms=self.network.now_ms))
            self._send()

    def summary(self):
        return dict(confirmed_version=None if self.sender.base is None else self.sender.base[0],
            attempts=sum(e['kind']=='attempt' for e in self.events),
            duplicates=sum(e['kind']=='duplicate' for e in self.events),
            full_refreshes=sum(e['kind']=='full_refresh' for e in self.events),
            receiver_commits=self.receiver.commits,pending_snapshots=len(self.queue),
            outstanding=self.current is not None,failed=self.failed,
            attempt_data_bytes=self.sender.sent_bytes,
            scope='Bounded feature-route recovery component only; ACK/NACK network jobs separately charged. No control-message recovery or detector integration yet.')
