"""One deterministic whole-feature-message erasure after logical service.
No radio or datagram-loss model; no automatic retry or hidden receipt.
"""
import heapq
import math
from event_network import MessageNetwork,Receipt


class RecoveryNetwork(MessageNetwork):
    def __init__(self,*,erase_kind=None,erase_count=0,**kwargs):
        super().__init__(**kwargs)
        if erase_count<0:raise ValueError('Nonnegative erasure count required')
        self.erase_kind=erase_kind;self.erase_count=erase_count;self.losses=[]
        self._timers={};self._timer_id=0

    def call_at(self,time_ms,callback):
        if not math.isfinite(time_ms) or time_ms<self.now_ms:raise ValueError('Timer in past')
        self._timer_id+=1;key=-self._timer_id;self._timers[key]=callback
        self._schedule(time_ms,2,'timer',key)


    def advance_to(self,time_ms):
        if not math.isfinite(time_ms) or time_ms<self.now_ms:raise ValueError('Monotonic finite logical time required')
        while self._heap and self._heap[0][0]<=time_ms:
            self.now_ms,_,_,event,message_id=heapq.heappop(self._heap)
            if event=='timer':
                self._timers.pop(message_id)();self._pump();continue
            job=self.jobs[message_id]
            if event=='generated':
                job['state']='waiting_dependencies';self._ready(message_id);self._pump()
                continue
            if len(self.losses)<self.erase_count and job['kind']==self.erase_kind:
                job['state']='lost';job['lost_ms']=self.now_ms
                self.losses.append({k:job[k] for k in ('message_id','kind','sender','receiver','frame','tx_start_ms','lost_ms','udp_payload_bytes')})
                self._busy=False;self._pump();continue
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

    def summary(self):
        result=super().summary()
        result['loss_audit']=dict(erased_messages=len(self.losses),erased_logical_udp_payload_bytes=sum(x['udp_payload_bytes'] for x in self.losses),scope='Configured first N messages of one kind erased after full logical service; carrier/receiver never invoked for erased message. Logical lost workload consumes simulated budget; not actual socket-sent bytes. No retry, radio or packet-loss probability.')
        result['scope']='Finite FIFO with deterministic whole-message erasure; no retransmission. See loss_audit; old per-route reliable scope describes actor only, not this lossy end-to-end test.'
        return result
