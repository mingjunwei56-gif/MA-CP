import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PLATFORM=HERE.parents[1]
sys.path.insert(0,str(PLATFORM))
sys.path.insert(0,str(HERE.parent/'channel_interface_v1'))
sys.path.insert(0,str(HERE.parent/'channel_interface_udp_v1'))
import unittest
import numpy as np
from event_network import MessageNetwork
from wire import encode,decode
from udp_wire import UdpCarrier
from incremental_codec import Receiver,encode as encode_feature,ACK,checksum,route_id


def memory(payload,sender,receiver):return payload,{}


class EventTests(unittest.TestCase):
    def test_submit_is_not_receive_and_no_future_visibility(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=memory)
        mid=n.submit(kind='test',sender='a',receiver='b',frame=0,payload=b'hello',generated_ms=5)
        self.assertNotIn(mid,n.receipts);n.advance_to(4)
        self.assertEqual(n.available(receiver='b',frame=0,deadline_ms=4),[])
        n.advance_to(5);self.assertEqual(n.receipts[mid].payload,b'hello')
        with self.assertRaises(ValueError):n.advance_to(4)
        with self.assertRaises(ValueError):n.available(receiver='b',frame=0,deadline_ms=6)

    def test_dependency_blocks_until_actual_receipt(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=memory)
        request=n.submit(kind='request',sender='b',receiver='a',frame=0,payload=b'request',generated_ms=5)
        feature=n.submit(kind='feature',sender='a',receiver='b',frame=0,payload=b'feature',generated_ms=0,dependencies=[request])
        n.advance_to(4);self.assertEqual(n.jobs[feature]['state'],'waiting_dependencies')
        n.advance_to(5);self.assertEqual([e['message_id'] for e in n.events],[request,feature])
        self.assertEqual(n.jobs[feature]['ready_ms'],5)

    def test_actual_ack_delivery_controls_incremental_base(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=memory)
        receiver=Receiver();key=('scene','a','b',0);base={};a=np.ones((2,4,4),dtype=np.float16)
        full,_=encode_feature(key,a,0)
        def received_feature(receipt):
            restored,ack=receiver.receive(key,receipt.payload)
            self.assertEqual(restored.tobytes(),a.tobytes());self.assertFalse(base)
            def received_ack(receipt):
                self.assertEqual(ACK.unpack(receipt.payload),(b'CA01',route_id(key),0,checksum(a)))
                base['confirmed']=(0,a.copy())
            n.submit(kind='ack',sender='b',receiver='a',frame=0,payload=ack,
                     generated_ms=10,dependencies=[receipt.message_id],on_delivery=received_ack)
        n.submit(kind='feature',sender='a',receiver='b',frame=0,payload=full,generated_ms=0,on_delivery=received_feature)
        n.advance_to(9);self.assertFalse(base)
        n.advance_to(10);self.assertIn('confirmed',base)
        changed=a.copy();changed[0,0,0]=2;delta,stats=encode_feature(key,changed,1,base['confirmed'])
        self.assertEqual(stats['mode'],'delta')
        delta_id=n.submit(kind='feature',sender='a',receiver='b',frame=1,payload=delta,generated_ms=10)
        n.advance_to(10);restored,_=receiver.receive(key,n.receipts[delta_id].payload)
        self.assertEqual(restored.tobytes(),changed.tobytes())

    def test_shared_both_directions_and_exact_boundary(self):
        # Scheduler arithmetic test, not a chosen deployment condition.
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=memory)
        a=n.submit(kind='data',sender='a',receiver='b',frame=0,payload=b'a'*972,generated_ms=0)
        b=n.submit(kind='ack',sender='b',receiver='a',frame=0,payload=b'b'*972,generated_ms=0)
        n.advance_to(8)
        self.assertIn(a,n.receipts);self.assertNotIn(b,n.receipts)
        n.advance_to(16);self.assertEqual(n.jobs[b]['tx_start_ms'],8)

    def test_all_nine_message_classes_over_udp_unlimited(self):
        carrier=UdpCarrier(1200,5.)
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=carrier.deliver)
        kinds=['receiver_pose','sender_pose_alignment','session_config','demand_feedback',
               'supply_confidence_logits','request_alignment_context','feature_update','feature_ack','late_detection_candidates']
        try:
            for i,kind in enumerate(kinds):
                payload=encode(dict(kind=kind,frame=0),{'values':np.zeros(100 if i!=4 else 70000,dtype='<f4')})
                n.submit(kind=kind,sender='a' if i%2 else 'b',receiver='b' if i%2 else 'a',
                         frame=0,payload=payload,generated_ms=0)
            self.assertEqual(n.summary()['delivered'],0)
            n.advance_to(0);self.assertEqual(n.summary()['delivered'],9)
            self.assertTrue(all(r.completed_ms==0 for r in n.receipts.values()))
            for receipt in n.receipts.values():self.assertEqual(decode(receipt.payload)[0]['kind'],receipt.kind)
        finally:carrier.close()

    def test_corruption_and_invalid_dependency_fail_closed(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=lambda p,s,r:(b'wrong',{}))
        with self.assertRaises(ValueError):n.submit(kind='x',sender='a',receiver='b',frame=0,payload=b'x',generated_ms=0,dependencies=[99])
        mid=n.submit(kind='x',sender='a',receiver='b',frame=0,payload=b'x',generated_ms=0)
        with self.assertRaises(AssertionError):n.advance_to(0)
        self.assertNotIn(mid,n.receipts);self.assertEqual(n.jobs[mid]['state'],'failed')


if __name__=='__main__':unittest.main(verbosity=2)
