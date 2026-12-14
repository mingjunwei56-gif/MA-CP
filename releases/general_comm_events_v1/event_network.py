"""Causal application-message scheduler, independent of detector and codec.

One shared bidirectional nonpreemptive FIFO resource. No loss/retry/cancellation.
rate_mbps=None means unlimited logical service. UDP delivery wall time never
advances logical time. This is not a radio or MAC model.
"""
from collections import deque
from dataclasses import dataclass
import heapq
import math


@dataclass(frozen=True)
class Receipt:
    message_id:int
    kind:str
    sender:str
    receiver:str
    frame:int
    generated_ms:float
    completed_ms:float
    payload:bytes


class MessageNetwork:
    def __init__(self,*,datagram_bytes,rate_mbps,carrier):
        if not 28<datagram_bytes<=65507:raise ValueError('Invalid UDP payload bound')
        if rate_mbps is not None and (not math.isfinite(rate_mbps) or rate_mbps<=0):
            raise ValueError('Positive finite rate, or None for unlimited')
        if not callable(carrier):raise ValueError('Explicit byte carrier required')
        self.datagram_bytes=datagram_bytes;self.rate_mbps=rate_mbps;self.carrier=carrier
        self.now_ms=0.;self.jobs={};self.receipts={};self.events=[]
        self._heap=[];self._sequence=0;self._queue=deque();self._busy=False
        self._dependents={}

    def _schedule(self,time,priority,event,message_id):
        self._sequence+=1
        heapq.heappush(self._heap,(time,priority,self._sequence,event,message_id))

    def submit(self,*,kind,sender,receiver,frame,payload,generated_ms,dependencies=(),on_delivery=None):
        if not isinstance(payload,bytes) or not payload:raise ValueError('Immutable nonempty bytes required')
        if str(sender)==str(receiver):raise ValueError('Inter-agent message required')
        if not math.isfinite(generated_ms) or generated_ms<self.now_ms:raise ValueError('Generation cannot precede current logical time')
        deps=tuple(dependencies)
        if len(set(deps))!=len(deps) or any(d not in self.jobs for d in deps):
            raise ValueError('Dependencies must be distinct previously submitted message IDs')
        if on_delivery is not None and not callable(on_delivery):raise ValueError('Invalid receipt handler')
        message_id=len(self.jobs)
        fragments=math.ceil(len(payload)/(self.datagram_bytes-28))
        self.jobs[message_id]=dict(message_id=message_id,kind=kind,sender=str(sender),receiver=str(receiver),
            frame=frame,payload=payload,generated_ms=float(generated_ms),dependencies=deps,
            on_delivery=on_delivery,state='submitted',ready_ms=None,tx_start_ms=None,completed_ms=None,
            application_bytes=len(payload),udp_datagrams=fragments,udp_payload_bytes=len(payload)+28*fragments)
        for dependency in deps:self._dependents.setdefault(dependency,[]).append(message_id)
        self._schedule(float(generated_ms),1,'generated',message_id)
        return message_id

    def _ready(self,message_id):
        job=self.jobs[message_id]
        if job['state']!='waiting_dependencies':return
        if not all(d in self.receipts for d in job['dependencies']):return
        job['ready_ms']=self.now_ms;job['state']='queued';self._queue.append(message_id)

    def _pump(self):
        if self._busy or not self._queue:return
        message_id=self._queue.popleft();job=self.jobs[message_id]
        job['state']='transmitting';job['tx_start_ms']=self.now_ms;self._busy=True
        duration=0. if self.rate_mbps is None else job['udp_payload_bytes']*8/(self.rate_mbps*1000)
        self._schedule(self.now_ms+duration,0,'complete',message_id)

    def advance_to(self,time_ms):
        if not math.isfinite(time_ms) or time_ms<self.now_ms:raise ValueError('Monotonic finite logical time required')
        while self._heap and self._heap[0][0]<=time_ms:
            self.now_ms,_,_,event,message_id=heapq.heappop(self._heap)
            job=self.jobs[message_id]
            if event=='generated':
                job['state']='waiting_dependencies';self._ready(message_id);self._pump()
                continue
            try:
                received,carrier_stats=self.carrier(job['payload'],job['sender'],job['receiver'])
                if received!=job['payload']:raise AssertionError('Carrier bytes differ; no original-payload bypass')
                # If carrier exposes actual UDP counts, they must match service accounting.
                for field in ('udp_datagrams','udp_payload_bytes'):
                    if field in carrier_stats and carrier_stats[field]!=job[field]:raise AssertionError('Carrier accounting mismatch')
            except Exception:
                job['state']='failed';self._busy=False
                raise
            receipt=Receipt(message_id,job['kind'],job['sender'],job['receiver'],job['frame'],
                            job['generated_ms'],self.now_ms,received)
            self.receipts[message_id]=receipt;job['state']='delivered';job['completed_ms']=self.now_ms
            self.events.append({k:job[k] for k in ('message_id','kind','sender','receiver','frame','generated_ms',
                'ready_ms','tx_start_ms','completed_ms','dependencies','application_bytes','udp_datagrams','udp_payload_bytes')})
            self._busy=False
            for dependent in self._dependents.get(message_id,[]):self._ready(dependent)
            if job['on_delivery'] is not None:job['on_delivery'](receipt)
            self._pump()
        self.now_ms=float(time_ms)

    def available(self,*,receiver,frame,deadline_ms):
        if not math.isfinite(deadline_ms) or deadline_ms>self.now_ms:
            raise ValueError('Advance logical time to deadline before selecting')
        return [r for r in self.receipts.values() if r.receiver==str(receiver) and
                r.frame==frame and r.completed_ms<=deadline_ms]

    def summary(self):
        states={}
        for job in self.jobs.values():states[job['state']]=states.get(job['state'],0)+1
        return dict(logical_now_ms=self.now_ms,submitted=len(self.jobs),delivered=len(self.receipts),states=states,
            started_message_udp_payload_bytes=sum(j['udp_payload_bytes'] for j in self.jobs.values() if j['tx_start_ms'] is not None),
            completed_message_udp_payload_bytes=sum(j['udp_payload_bytes'] for j in self.jobs.values() if j['state']=='delivered'),
            scope='One shared bidirectional FIFO, whole-message nonpreemptive service, zero propagation/compute delay. Unlimited or configured effective payload service budget; no physical radio, loss/retry/deadline policy or detector integration. Carrier wall time excluded from logical clock.')
