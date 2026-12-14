"""Timing checks for a live model using C22 reserved TB opportunities."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'releases/resource_clock_c22'))
from slot_network import SlotNetwork

class SlotPilotNetwork(SlotNetwork):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.lossless_reference=self.expected_clean
        # Lossless channel does not imply input arrives before deadline.
        self.expected_clean=False

def check_slot_timing(network,flows,used_counts,frames,case):
    plans={e['message_id']:e for e in network.service_events}
    for mid,receipt in network.receipts.items():
        if mid not in plans or receipt.completed_ms!=plans[mid]['last_tb_finish_ms']:
            raise AssertionError('Receipt not at last TB completion')
    for first,second in zip(network.service_events,network.service_events[1:]):
        if first['last_tb_finish_ms']>second['first_grant_ms']:raise AssertionError('Shared grants overlap')
    for e in network.service_events:
        if e['first_grant_ms']<e['dispatch_ms'] or e['first_grant_ms']%network.slot_ms!=0:
            raise AssertionError('Slot alignment/readiness violated')
    if network.lossless_reference and network.losses:raise AssertionError('Unexpected loss in LOS timing pilot')
    routes=[link for flow in flows.values() for link in flow.links.values()]
    return dict(status='SLOT_TIMING_CHECKED',receipts_checked=len(network.receipts),
        service_plans=len(plans),lossless_reference=network.lossless_reference,
        completed_service_messages=sum(j['state'] in ('delivered','lost') for j in network.jobs.values()),
        active_service_messages=sum(j['state']=='transmitting' for j in network.jobs.values()),
        feature_confirmations=sum(sum(e['kind']=='confirmed' for e in l.events) for l in routes),
        failed_feature_routes=sum(l.failed is not None for l in routes),
        pending_control_transfers=sum(not t['confirmed'] and not t['failed'] for f in flows.values() for t in f.control_transfers),
        note='Timing invariants only; does not require all messages recovered/by-deadline. Stops at final detection deadline; future reserved slots are plans, not completed traffic.')
