import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;PLATFORM=HERE.parents[1]
for path in (PLATFORM,HERE.parent/'channel_interface_v1',HERE.parent/'channel_interface_udp_v1',HERE.parent/'general_comm_events_v1'):
    sys.path.insert(0,str(path))
import unittest
import numpy as np
from event_interface import EventLedger
from interface import WireSession
from udp_wire import UdpLedger


def controls(ledger,frame):
    ledger.begin(frame,0);a={'values':np.zeros(4,dtype='<f4')}
    ledger.exchange('receiver_pose','ego','a',a)
    ledger.exchange('sender_pose_alignment','a','ego',a)
    if frame==0:ledger.exchange('session_config','ego','a',a)
    ledger.exchange('demand_feedback','ego','a',a)
    ledger.exchange('supply_confidence_logits','a','ego',a)
    ledger.exchange('request_alignment_context','ego','a',a)


class BridgeTests(unittest.TestCase):
    def test_application_and_udp_accounting_match_previous_carrier(self):
        baseline=UdpLedger(1200,5.);events=EventLedger(1200,5.)
        try:
            for ledger in (baseline,events):
                controls(ledger,0)
                session=WireSession(ledger)
                session.transmit(('0','a','ego',0),np.ones((4,8,8),dtype=np.float16))
                ledger.exchange('late_detection_candidates','a','ego',{'boxes':np.zeros((0,7),dtype='<f4')})
            self.assertEqual(baseline.summary(),events.summary())
            for old,new in zip(baseline.events,events.events):
                self.assertEqual(old['message_crc32'],new['message_crc32'])
                self.assertEqual(old['udp_payload_bytes'],new['udp_payload_bytes'])
        finally:baseline.close();events.close()

    def test_complete_roundtrip_dependencies_and_next_delta(self):
        ledger=EventLedger(1200,5.);session=WireSession(ledger)
        try:
            a=np.ones((4,96,352),dtype=np.float16);key=('0','a','ego',0)
            for frame in range(2):
                controls(ledger,frame);a=a.copy();a[:,0,0]=frame
                restored,stats=session.transmit(key,a)
                self.assertEqual(a.tobytes(),restored.tobytes())
                if frame:self.assertEqual(stats['mode'],'delta')
                ledger.exchange('late_detection_candidates','a','ego',{'boxes':np.zeros((0,7),dtype='<f4')})
            report=ledger.event_summary()
            self.assertTrue(report['all_dependencies_delivered_before_send'])
            self.assertEqual(report['delivered'],len(ledger.events))
            self.assertEqual(len(ledger.network_summary()['message_classes_via_udp']),9)
            self.assertEqual({e['logical_completed_ms'] for e in ledger.events},{0.})
        finally:ledger.close()

    def test_missing_request_or_ack_rejected(self):
        ledger=EventLedger(1200,5.)
        try:
            ledger.begin(0,0)
            with self.assertRaises(ValueError):ledger.exchange('feature_update','a','ego',{'ci01':np.zeros(10,dtype='u1')},scale=0,version=0,base_version=None)
            controls(ledger,0)
            with self.assertRaisesRegex(ValueError,'ACK'):
                ledger.exchange('feature_update','a','ego',{'ci01':np.zeros(10,dtype='u1')},scale=0,version=1,base_version=0)
        finally:ledger.close()


if __name__=='__main__':unittest.main(verbosity=2)
