"""Conditional dedicated-grant slot service for existing complete message gate."""
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'releases/complete_channel_c21'))
from complete_network import CompleteChannelNetwork
from packetization import pack
from udp_fragments import fragment

def service_plan(payload,tbs,ready_ms,slot_ms,period_slots=1):
    if not math.isfinite(ready_ms) or ready_ms<0 or not math.isfinite(slot_ms) or slot_ms<=0:
        raise ValueError('Nonnegative finite ready time, positive slot duration')
    if not isinstance(period_slots,int) or period_slots<1:raise ValueError('Positive integer grant interval')
    count=sum(len(pack(packet,tbs)) for packet in fragment(payload,0,1200))
    # Floor boundary only if exactly representable; never schedule before readiness.
    interval=slot_ms*period_slots
    first=math.ceil(ready_ms/interval)
    start=first*interval;finish=(first+count-1)*interval+slot_ms
    if start<ready_ms or finish<=start:raise AssertionError('Invalid slot plan')
    return dict(tb_count=count,first_grant_ms=start,last_tb_finish_ms=finish,
        alignment_wait_ms=start-ready_ms,reserved_service_span_ms=finish-start,
        padded_mac_bytes=count*tbs)

class SlotNetwork(CompleteChannelNetwork):
    def __init__(self,*,frozen_profile,grant_policy,**kwargs):
        super().__init__(**kwargs)
        if self.datagram_bytes!=1200:raise ValueError('Frozen packet profile requires1200byte UDP bound')
        fp=Path(frozen_profile);gp=Path(grant_policy)
        self.frozen=json.loads(fp.read_text());self.grants=json.loads(gp.read_text())
        if self.frozen['schema']!='conditional-simulator-grid-power-v1':raise ValueError('Expected C14')
        if self.grants['schema']!='conditional-shared-grant-policy-v1' or self.grants['tb_per_grant']!=1 or self.grants['first_grant_slot']!=0:raise ValueError('Unsupported grant policy')
        scs=self.frozen['inputs']['scs_hz'];mu=math.log2(scs/15000)
        if not mu.is_integer() or not 0<=mu<=4:raise ValueError('Normal-CP numerology unsupported')
        self.slot_ms=1/(2**int(mu));self.period_slots=self.grants['grant_period_slots']
        cases={c['mcs']:c['tbs_bytes'] for c in self.frozen['inherited_tbs_cases']}
        if any(tbs!=cases.get(self.mcs) for tbs,_ in self.lookup.values()):raise ValueError('TBS differs from frozen grant')
        self.rate_mbps=None # Explicitly replaced by slot service, not a second rate limit.
        self.service_events=[]
        self.resource_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (fp,gp)}
    def _pump(self):
        if self._busy or not self._queue:return
        mid=self._queue.popleft();job=self.jobs[mid]
        key=(job['frame'],tuple(sorted((job['sender'],job['receiver']))))
        if key not in self.lookup:raise ValueError('Missing slot allocation link/frame')
        tbs,_=self.lookup[key];plan=service_plan(job['payload'],tbs,self.now_ms,self.slot_ms,self.period_slots)
        job['state']='transmitting';job['tx_start_ms']=plan['first_grant_ms'];self._busy=True
        event=dict(message_id=mid,kind=job['kind'],frame=job['frame'],dispatch_ms=self.now_ms,
                   tbs_bytes=tbs,slot_ms=self.slot_ms,**plan)
        self.service_events.append(event)
        self._schedule(plan['last_tb_finish_ms'],0,'complete',mid)
    def gate(self,job):
        result=super().gate(job)
        plan=self.service_events[-1];actual=self.tb_events[-1]
        if plan['message_id']!=job['message_id'] or plan['tb_count']!=actual['counts']['tb_attempted']:
            raise AssertionError('Planned versus attempted TB mismatch')
        return result
    def summary(self):
        result=super().summary()
        result['resource_clock']=dict(slot_ms=self.slot_ms,policy=self.grants,source_sha256=self.resource_hashes,
            scheduled_messages=len(self.service_events),planned_tbs=sum(e['tb_count'] for e in self.service_events),
            scope='Conditional guaranteed shared grant,1TB per configured slot opportunity, message receipt at last TB end. Replaces Mbps duration. No MAC contention/resource selection/HARQ; pending message may occupy future slots beyond final deadline. No TB partial progress ledger or early abandon.')
        return result
