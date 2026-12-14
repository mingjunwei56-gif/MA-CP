"""All declared application kinds gated by conditional TB receipt."""
import hashlib
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'releases/model_channel_c20'))
from model_network import ModelChannelNetwork
from closed_network import ClosedNetwork

KINDS={'receiver_pose','sender_pose_alignment','session_config','demand_feedback',
       'supply_confidence_logits','request_alignment_context','late_detection_candidates',
       'control_ack','feature_update','feature_ack','feature_nack'}

class CompleteChannelNetwork(ModelChannelNetwork):
    def gate(self,job):
        if job['kind'] not in KINDS:raise ValueError(('Undeclared message kind; no ideal fallback',job['kind']))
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
    def summary(self):
        result=super().summary();by_kind={}
        for event in self.tb_events:
            group=by_kind.setdefault(event['kind'],dict(attempts=0,complete=0,incomplete=0,padded_mac_bytes=0))
            group['attempts']+=1;group['complete']+=int(event['complete']);group['incomplete']+=int(not event['complete'])
            group['padded_mac_bytes']+=event['counts']['padded_mac_bytes']
        result['channel']['by_kind']=by_kind
        result['channel']['scope']='All declared application kinds TB-gated before localhost UDP/callback. Actual dependency graph prevents downstream generation after control loss. Existing effective FIFO budget retained separately from PHY MAC ledger. Conditional reciprocal flat TBLER; not calibrated PC5.'
        return result

def check_complete_recovery(network,flows,used_counts,frames,case):
    if network.expected_clean:
        from acceptance_checks import check_recovery
        result=check_recovery(network,flows,used_counts,frames,'clean')
        if len(network.tb_events)!=len(network.events):raise AssertionError('Delivered messages bypassed TB gate')
        return result
    routes=[link for flow in flows.values() for link in flow.links.values()]
    if all(p==1. for _,p in network.lookup.values()):
        if network.receipts or any(r['remote_agents'] for r in used_counts):raise AssertionError('Erased complete-interface inputs used')
        if any(state['received'] for flow in flows.values() for state in flow.control_transfers):raise AssertionError('Control falsely received')
    failures=[event for flow in flows.values() for event in flow.failures]
    return dict(status='DEGRADED_COMPLETE_INTERFACE_RECORDED',created_feature_routes=len(routes),
        feature_attempts=sum(l.summary()['attempts'] for l in routes),
        feature_confirmations=sum(sum(e['kind']=='confirmed' for e in l.events) for l in routes),
        failed_feature_routes=sum(l.failed is not None for l in routes),
        control_retry_exhaustions=sum(e.get('reason')=='control_retry_exhausted' for e in failures),
        feature_enqueue_rejections=sum(e.get('kind')=='feature_update' for e in failures),
        pending_control_transfers=sum(not t['confirmed'] and not t['failed'] for f in flows.values() for t in f.control_transfers),
        failure_records=failures,all_routes_recovered=False)
