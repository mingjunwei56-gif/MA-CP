import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,str(HERE.parent/'channel_interface_v1'))
import unittest
import numpy as np
from wire import Ledger
from udp_wire import UdpLedger,UdpCarrier
from interface import WireSession


class CarrierTests(unittest.TestCase):
    def test_all_declared_kinds_both_directions_match_memory(self):
        reference=Ledger();udp=UdpLedger(1200,5.)
        reference.begin(0,0);udp.begin(0,0)
        cases=[('receiver_pose','ego','a',{'pose':np.zeros(6,dtype='<f8')}),
               ('sender_pose_alignment','a','ego',{'matrix':np.eye(4,dtype='<f4')}),
               ('session_config','ego','a',{'config':np.zeros(129,dtype='u1')}),
               ('demand_feedback','ego','a',{'bitmap':np.zeros(16896,dtype='u1')}),
               ('supply_confidence_logits','a','ego',{'logits':np.zeros((2,96,352),dtype='<f4')}),
               ('request_alignment_context','ego','a',{'affine':np.zeros((2,3),dtype='<f8')}),
               ('feature_update','a','ego',{'ci01':np.arange(314976,dtype='u1')}),
               ('feature_ack','ego','a',{'ack':np.zeros(20,dtype='u1')}),
               ('late_detection_candidates','a','ego',{'boxes':np.zeros((0,7),dtype='<f4'),'logits':np.zeros(0,dtype='<f4')})]
        try:
            for kind,sender,receiver,payload in cases:
                a=reference.exchange(kind,sender,receiver,payload)
                b=udp.exchange(kind,sender,receiver,payload)
                for name in a:self.assertEqual(a[name].tobytes(),b[name].tobytes())
            self.assertEqual(reference.summary(),udp.summary())
            for a,b in zip(reference.events,udp.events):self.assertEqual(a['message_crc32'],b['message_crc32'])
            stats=udp.network_summary()
            self.assertEqual(len(stats['message_classes_via_udp']),9)
            self.assertEqual(set(stats['by_direction']),{'ego->a','a->ego'})
            self.assertEqual(stats['udp_payload_bytes'],udp.summary()['application_bytes']+stats['udp_fragment_header_bytes'])
        finally:udp.close()
        self.assertFalse(udp.carrier.nodes)

    def test_feature_cache_and_actual_reverse_ack(self):
        ledger=UdpLedger(1200,5.);ledger.begin(0,0);session=WireSession(ledger)
        try:
            key=('scene','sender','ego',0);a=np.ones((4,96,352),dtype=np.float16)
            received,first=session.transmit(key,a)
            self.assertEqual(a.tobytes(),received.tobytes())
            a[:,0,0]=0;received,second=session.transmit(key,a)
            self.assertEqual(second['mode'],'delta');self.assertEqual(a.tobytes(),received.tobytes())
            self.assertEqual(ledger.network_summary()['by_kind']['feature_ack']['messages'],2)
        finally:ledger.close()

    def test_invalid_settings_fail(self):
        with self.assertRaises(ValueError):UdpCarrier(28,5.)
        with self.assertRaises(ValueError):UdpCarrier(1200,float('inf'))


if __name__=='__main__':unittest.main(verbosity=2)
