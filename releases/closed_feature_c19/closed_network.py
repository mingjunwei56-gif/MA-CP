"""B9 timers/recovery with byte-accurate TB carrier, zero service time."""
import heapq
import math
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT,ROOT/'releases/general_comm_events_v1',ROOT/'releases/general_comm_recovery_b9',ROOT/'releases/packet_tb_c8'):
    sys.path.insert(0,str(path))
from recovery_network import RecoveryNetwork
from event_network import Receipt
from packetization import pack,unpack
from udp_fragments import fragment,Reassembler

class ClosedNetwork(RecoveryNetwork):
    def __init__(self,tbs,probability,seed,drop_first_kind=None):
        super().__init__(datagram_bytes=1200,rate_mbps=None,carrier=lambda *a:None)
        self.tbs=tbs;self.probability=probability;self.rng=random.Random(seed)
        self.drop_first_kind=drop_first_kind;self.injected=False
        self.counts=dict(tb_attempted=0,tb_erased=0,padded_mac_bytes=0,messages_complete=0,messages_incomplete=0)
    def transport(self,job):
        assembler=Reassembler(10.);complete=None
        forced=self.drop_first_kind==job['kind'] and not self.injected
        if forced:self.injected=True
        for di,packet in enumerate(fragment(job['payload'],job['message_id'],1200)):
            blocks=pack(packet,self.tbs);received=[]
            for bi,block in enumerate(blocks):
                self.counts['tb_attempted']+=1;self.counts['padded_mac_bytes']+=len(block['wire'])
                erase=self.rng.random()<self.probability or (forced and di==0 and bi==0)
                self.counts['tb_erased']+=int(erase)
                if not erase:received.append(block['wire'])
            restored=unpack(received)
            if restored is not None:
                result=assembler.receive(restored,0.)
                if result is not None:complete=result
        if complete is not None and complete!=job['payload']:raise AssertionError('Carrier changed bytes')
        self.counts['messages_complete' if complete is not None else 'messages_incomplete']+=1
        return complete
    def advance_to(self,time_ms):
        if not math.isfinite(time_ms) or time_ms<self.now_ms:raise ValueError('Monotonic time required')
        while self._heap and self._heap[0][0]<=time_ms:
            self.now_ms,_,_,event,mid=heapq.heappop(self._heap)
            if event=='timer':self._timers.pop(mid)();self._pump();continue
            job=self.jobs[mid]
            if event=='generated':
                job['state']='waiting_dependencies';self._ready(mid);self._pump();continue
            payload=self.transport(job);self._busy=False
            if payload is None:
                job['state']='lost';job['lost_ms']=self.now_ms;self._pump();continue
            receipt=Receipt(mid,job['kind'],job['sender'],job['receiver'],job['frame'],job['generated_ms'],self.now_ms,payload)
            self.receipts[mid]=receipt;job['state']='delivered';job['completed_ms']=self.now_ms
            for dependent in self._dependents.get(mid,[]):self._ready(dependent)
            if job['on_delivery'] is not None:job['on_delivery'](receipt)
            self._pump()
        self.now_ms=float(time_ms)
