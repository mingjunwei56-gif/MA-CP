"""TB-gated live model feature/feedback receipt with existing causal recovery."""
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'releases/general_comm_events_v1',ROOT/'releases/general_comm_recovery_b9',ROOT/'releases/closed_feature_c19'):
    sys.path.insert(0,str(path))
from recovery_network import RecoveryNetwork
from closed_network import ClosedNetwork
from event_network import Receipt

class ModelChannelNetwork(RecoveryNetwork):
    def __init__(self,*,delivery_dir,condition,mcs,**kwargs):
        super().__init__(**kwargs)
        directory=Path(delivery_dir);summary_path=directory/'result.json';rows_path=directory/'delivery_trials.jsonl'
        summary=json.loads(summary_path.read_text())
        if summary['schema']!='allocated-delivery-comparison-v1':raise ValueError('Expected C16 allocated delivery evidence')
        rows=[json.loads(s) for s in rows_path.read_text().splitlines() if s.strip()]
        if len(rows)!=summary['trial_cases']:raise ValueError('Evidence count mismatch')
        self.lookup={}
        for r in rows:
            if (r['assumed_condition'],r['mcs'])!=(condition,mcs):continue
            key=(r['frame'],tuple(sorted((str(r['sender']),str(r['receiver'])))))
            value=(r['tbs_bytes'],r['reference']['reference_tbler'])
            if key in self.lookup and self.lookup[key]!=value:raise ValueError('Ambiguous reciprocal evidence')
            self.lookup[key]=value
        if not self.lookup:raise ValueError('Empty selected scenario')
        self.expected_clean=all(p==0. for _,p in self.lookup.values())
        self.condition=condition;self.mcs=mcs;self.tb_events=[]
        self.counts=dict(tb_attempted=0,tb_erased=0,padded_mac_bytes=0,messages_complete=0,messages_incomplete=0)
        self.drop_first_kind=None;self.injected=False
        self.evidence_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (summary_path,rows_path)}
    def gate(self,job):
        if job['kind'] not in ('feature_update','feature_ack','feature_nack'):return job['payload']
        key=(job['frame'],tuple(sorted((job['sender'],job['receiver']))))
        if key not in self.lookup:raise ValueError(('Missing actual frame/route budget',key))
        self.tbs,self.probability=self.lookup[key]
        seed=int.from_bytes(hashlib.sha256(json.dumps([self.condition,self.mcs,job['message_id'],job['kind'],303]).encode()).digest()[:8],'big')
        self.rng=random.Random(seed);before=dict(self.counts)
        restored=ClosedNetwork.transport(self,job)
        self.tb_events.append(dict(message_id=job['message_id'],kind=job['kind'],frame=job['frame'],
            tbs_bytes=self.tbs,tbler=self.probability,complete=restored is not None,
            counts={k:self.counts[k]-before[k] for k in self.counts}))
        return restored
    def advance_to(self,time_ms):
        if not math.isfinite(time_ms) or time_ms<self.now_ms:raise ValueError('Monotonic time required')
        while self._heap and self._heap[0][0]<=time_ms:
            self.now_ms,_,_,event,mid=heapq.heappop(self._heap)
            if event=='timer':self._timers.pop(mid)();self._pump();continue
            job=self.jobs[mid]
            if event=='generated':
                job['state']='waiting_dependencies';self._ready(mid);self._pump();continue
            restored=self.gate(job)
            if restored is None:
                job['state']='lost';job['lost_ms']=self.now_ms
                self.losses.append({k:job[k] for k in ('message_id','kind','sender','receiver','frame','tx_start_ms','lost_ms','udp_payload_bytes')})
                self._busy=False;self._pump();continue
            received,stats=self.carrier(restored,job['sender'],job['receiver'])
            if received!=restored:raise AssertionError('UDP changed restored bytes')
            for field in ('udp_datagrams','udp_payload_bytes'):
                if field in stats and stats[field]!=job[field]:raise AssertionError('Carrier accounting mismatch')
            receipt=Receipt(mid,job['kind'],job['sender'],job['receiver'],job['frame'],job['generated_ms'],self.now_ms,received)
            self.receipts[mid]=receipt;job['state']='delivered';job['completed_ms']=self.now_ms
            self.events.append({k:job[k] for k in ('message_id','kind','sender','receiver','frame','generated_ms','ready_ms','tx_start_ms','completed_ms','dependencies','application_bytes','udp_datagrams','udp_payload_bytes')})
            self._busy=False
            for dependent in self._dependents.get(mid,[]):self._ready(dependent)
            if job['on_delivery'] is not None:job['on_delivery'](receipt)
            self._pump()
        self.now_ms=float(time_ms)
    def summary(self):
        result=super().summary()
        result['channel']=dict(condition=self.condition,mcs=self.mcs,counts=self.counts,
            evidence_sha256=self.evidence_sha256,scope='Only feature update/ACK/NACK TB-gated before localhost UDP. Controls and late boxes retain original transport. Existing effective FIFO budget retained, not PHY airtime. Conditional reciprocal flat TBLER, independent erasures; no HARQ/SCI failures/interference or calibration.')
        result['loss_audit']['scope']='Actual feature/feedback message fails if TB reassembly incomplete; no receiver callback/UDP invocation. Lost attempts consume existing logical service budget. TB MAC ledger separate from UDP accounting.'
        return result

def check_channel_recovery(network,flows,used_counts,frames,case):
    if network.expected_clean:
        from acceptance_checks import check_recovery
        return check_recovery(network,flows,used_counts,frames,'clean')
    routes=[link for flow in flows.values() for link in flow.links.values()]
    if all(p==1. for _,p in network.lookup.values()):
        if any(l.receiver.commits for l in routes) or any(r['remote_agents'] for r in used_counts):
            raise AssertionError('Fully erased features reached cache/model')
    return dict(status='DEGRADED_STATE_RECORDED',feature_attempts=sum(l.summary()['attempts'] for l in routes),
        feature_confirmations=sum(sum(e['kind']=='confirmed' for e in l.events) for l in routes),
        failed_routes=sum(l.failed is not None for l in routes),outstanding_routes=sum(l.current is not None for l in routes),
        control_failures=sum(len(f.failures) for f in flows.values()),all_routes_recovered=False)
