"""Separate byte-oriented stop-and-wait endpoints. Caller supplies monotonic time.

No socket, MTU, radio or detector assumptions. Timeout is an explicit experiment
input, not a deployment recommendation. One outstanding snapshot per route.
"""
import hashlib
import math
from incremental_codec import (Receiver, encode, canonical, HEADER, ACK, NACK,
                               checksum, route_id, CacheBaseMismatch)


class Sender:
    def __init__(self,key,retry_timeout_s):
        if not math.isfinite(retry_timeout_s) or not retry_timeout_s>0:raise ValueError('Positive finite timeout required')
        self.key=key;self.timeout=retry_timeout_s;self.base=None
        self.pending=None;self.version=0;self.last_send=None;self.clock=None
        self.sent_bytes=0;self.retransmissions=0;self.sends=0

    def prepare(self,array):
        if self.pending is not None:raise ValueError('Outstanding snapshot')
        a=canonical(array).copy();message,_=encode(self.key,a,self.version,self.base)
        self.pending=(self.version,a,message);self.version+=1
        self.last_send=None;self.sends=0

    def poll(self,now):
        if not math.isfinite(now):raise ValueError('Finite clock required')
        if self.clock is not None and now<self.clock:raise ValueError('Clock went backwards')
        self.clock=now
        if self.pending is None:return None
        if self.last_send is not None and now-self.last_send<self.timeout:return None
        self.retransmissions+=int(self.sends>0);self.sends+=1
        self.last_send=now;message=self.pending[2];self.sent_bytes+=len(message)
        return message

    def feedback(self,message):
        if self.pending is None:return False
        version,a,_=self.pending
        if len(message)==ACK.size:
            if ACK.unpack(message)!=(b'CA01',route_id(self.key),version,checksum(a)):return False
            self.base=(version,a.copy());self.pending=None;return True
        if len(message)==NACK.size:
            magic,route,requested,_=NACK.unpack(message)
            expected=HEADER.unpack_from(self.pending[2])[8]
            if (magic,route,requested)!=(b'CN01',route_id(self.key),expected):return False
            full,_=encode(self.key,a,version,None)
            self.pending=(version,a,full);self.last_send=None
        return False


class ReceiverEndpoint:
    def __init__(self,key):
        self.key=key;self.decoder=Receiver();self.last_digest=None
        self.last_ack=None;self.feedback_bytes=0;self.commits=0

    def receive(self,message):
        digest=hashlib.sha256(message).digest()
        if digest==self.last_digest and self.key in self.decoder.cache:
            # Exact duplicate of most recent committed message: ACK, no reapply.
            self.feedback_bytes+=len(self.last_ack)
            return None,self.last_ack
        try:
            restored,reply=self.decoder.receive(self.key,message)
        except CacheBaseMismatch as error:
            self.feedback_bytes+=len(error.reply)
            return None,error.reply
        self.last_digest=digest;self.last_ack=reply;self.commits+=1
        self.feedback_bytes+=len(reply)
        return restored,reply


class AckLossAuditSession:
    """Synchronous recovery audit, NOT a time/deadline-aware network simulator.

    Advances a synthetic clock to retry once. Shared control injects one ACK
    erasure across all scene sessions. Receiver outputs cross only via bytes.
    """
    def __init__(self,control):
        self.control=control;self.links={}

    def transmit(self,key,array):
        a=canonical(array)
        if key not in self.links:
            self.links[key]=(Sender(key,1.),ReceiverEndpoint(key))
        sender,receiver=self.links[key]
        _,stats=encode(key,a,sender.version,sender.base)
        sender.prepare(a)
        data_before=sender.sent_bytes;feedback_before=receiver.feedback_bytes
        retries_before=sender.retransmissions
        now=0. if sender.clock is None else sender.clock+2.
        message=sender.poll(now);restored,ack=receiver.receive(message)
        if restored is None:raise AssertionError('Unexpected duplicate/base mismatch')
        dropped=not self.control.get('ack_dropped',False)
        if dropped:
            self.control['ack_dropped']=True
            # Feedback was emitted/charged but does not reach sender.
            assert sender.base is None
            retry=sender.poll(now+2.)
            duplicate,ack=receiver.receive(retry)
            assert duplicate is None
        if not sender.feedback(ack):raise AssertionError('ACK rejected')
        if restored.tobytes()!=a.tobytes():raise AssertionError('Reconstruction changed')
        sent=sender.sent_bytes-data_before;feedback=receiver.feedback_bytes-feedback_before
        stats.update(data_bytes=sent,ack_bytes=feedback,nack_bytes=0,
                     failed_delta_bytes=0,total_application_bytes=sent+feedback,
                     forced_refresh=False,bitwise_equal=True,
                     audit_ack_drops=int(dropped),
                     audit_retransmissions=sender.retransmissions-retries_before)
        return restored,stats
