"""Fixed extra one-way application delivery delay, separate from link service.
Not a radio propagation law or measured latency distribution.
"""
import heapq
import math
from event_network import MessageNetwork,Receipt


class DelayedMessageNetwork(MessageNetwork):
    def __init__(self,*,additional_delay_ms,**kwargs):
        if not math.isfinite(additional_delay_ms) or additional_delay_ms<0:
            raise ValueError('Explicit finite nonnegative additional delay required')
        super().__init__(**kwargs)
        self.additional_delay_ms=float(additional_delay_ms)

    def advance_to(self,time_ms):
        if not math.isfinite(time_ms) or time_ms<self.now_ms:raise ValueError('Monotonic finite logical time required')
        while self._heap and self._heap[0][0]<=time_ms:
            self.now_ms,_,_,event,message_id=heapq.heappop(self._heap)
            job=self.jobs[message_id]
            if event=='generated':
                job['state']='waiting_dependencies';self._ready(message_id);self._pump()
                continue
            if event=='complete':
                job['tx_completed_ms']=self.now_ms
                job['state']='in_flight';self._busy=False
                self._schedule(self.now_ms+self.additional_delay_ms,0,'deliver',message_id)
                if self.additional_delay_ms>0:self._pump()
                continue
            if event!='deliver':raise RuntimeError('Unknown event')
            try:
                received,carrier_stats=self.carrier(job['payload'],job['sender'],job['receiver'])
                if received!=job['payload']:raise AssertionError('Carrier bytes differ; no original-payload bypass')
                # If carrier exposes actual UDP counts, they must match service accounting.
                for field in ('udp_datagrams','udp_payload_bytes'):
                    if field in carrier_stats and carrier_stats[field]!=job[field]:raise AssertionError('Carrier accounting mismatch')
            except Exception:
                job['state']='failed'
                raise
            receipt=Receipt(message_id,job['kind'],job['sender'],job['receiver'],job['frame'],
                            job['generated_ms'],self.now_ms,received)
            self.receipts[message_id]=receipt;job['state']='delivered';job['completed_ms']=self.now_ms
            self.events.append({k:job[k] for k in ('message_id','kind','sender','receiver','frame','generated_ms',
                'ready_ms','tx_start_ms','tx_completed_ms','completed_ms','dependencies','application_bytes','udp_datagrams','udp_payload_bytes')})
            for dependent in self._dependents.get(message_id,[]):self._ready(dependent)
            if job['on_delivery'] is not None:job['on_delivery'](receipt)
            self._pump()
        self.now_ms=float(time_ms)

    def summary(self):
        result=super().summary()
        result['additional_one_way_delay_ms']=self.additional_delay_ms
        result['scope']='Shared FIFO service followed by fixed additional one-way application delivery delay for all messages including ACK. Service resource released before delayed arrival. Source compute delay zero. UDP localhost wall time excluded; no loss/radio or measured-delay claim.'
        return result
