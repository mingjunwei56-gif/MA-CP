import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;PLATFORM=HERE.parents[1]
for path in (PLATFORM,HERE.parent/'channel_interface_v1',HERE.parent/'channel_interface_udp_v1',HERE.parent/'general_comm_events_v1'):
    sys.path.insert(0,str(path))
import unittest
import numpy as np
from event_network import MessageNetwork
from async_feature_link import AsyncFeatureLink
from udp_wire import UdpCarrier


def memory(payload,sender,receiver):return payload,{}


class SenderTests(unittest.TestCase):
    def test_queued_snapshot_encodes_only_after_actual_ack(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=memory)
        link=AsyncFeatureLink(n,('s','a','ego',0));a=np.ones((4,16,20),dtype=np.float16)
        link.enqueue_ready_snapshot(a,frame=0,captured_ms=0)
        n.advance_to(1);b=a.copy();b[0,0,0]=2
        link.enqueue_ready_snapshot(b,frame=1,captured_ms=1);b[:]=99
        self.assertEqual(len(link.encodings),1);self.assertIsNone(link.confirmed_version)
        n.advance_to(1000)
        self.assertEqual(link.summary()['acknowledged_updates'],2)
        self.assertEqual(link.encodings[1]['base_version'],0)
        self.assertGreaterEqual(link.encodings[1]['encoded_ms'],link.acknowledgements[0]['ack_completed_ms'])
        self.assertEqual(link.deliveries[1]['array'][0,0,0],2)
        self.assertEqual(link.encodings[1]['mode'],'delta')

    def test_received_before_ack_and_late_not_retroactive(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=memory)
        link=AsyncFeatureLink(n,('s','a','ego',0));a=np.ones((4,16,20),dtype=np.float16)
        link.enqueue_ready_snapshot(a,frame=0,captured_ms=0)
        n.advance_to(1);self.assertIsNone(link.available_for_frame(0,deadline_ms=1))
        mid=link.encodings[0]['message_id'];arrival=n.jobs[mid]['udp_payload_bytes']*8/1000
        n.advance_to(arrival)
        self.assertIsNotNone(link.available_for_frame(0,deadline_ms=arrival))
        self.assertIsNone(link.confirmed_version)
        n.advance_to(1000)
        self.assertEqual(link.confirmed_version,0)
        self.assertIsNone(link.available_for_frame(0,deadline_ms=1))
        self.assertIsNone(link.available_for_frame(1,deadline_ms=1000))

    def test_competing_link_delays_reverse_ack(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=memory)
        a=AsyncFeatureLink(n,('s','a','ego',0));b=AsyncFeatureLink(n,('s','b','ego',0))
        values=np.ones((4,16,20),dtype=np.float16)
        a.enqueue_ready_snapshot(values,frame=0,captured_ms=0)
        b.enqueue_ready_snapshot(values,frame=0,captured_ms=0)
        a.enqueue_ready_snapshot(values,frame=1,captured_ms=0)
        n.advance_to(1000)
        first_a_ack=a.acknowledgements[0]['ack_completed_ms']
        self.assertGreater(first_a_ack,b.deliveries[0]['completed_ms'])
        self.assertGreaterEqual(a.encodings[1]['encoded_ms'],first_a_ack)
        self.assertEqual(n.summary()['delivered'],6)

    def test_unlimited_and_input_validation(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=memory)
        link=AsyncFeatureLink(n,('s','a','ego',0));a=np.ones((2,4,4),dtype=np.float16)
        link.enqueue_ready_snapshot(a,frame=0,captured_ms=0);n.advance_to(0)
        self.assertEqual(link.available_for_frame(0,deadline_ms=0)['array'].tobytes(),a.tobytes())
        self.assertEqual(link.confirmed_version,0)
        with self.assertRaises(ValueError):link.enqueue_ready_snapshot(a,frame=0,captured_ms=0)
        with self.assertRaises(ValueError):link.enqueue_ready_snapshot(a,frame=1,captured_ms=1)

    def test_finite_logical_service_with_actual_udp_carrier(self):
        carrier=UdpCarrier(1200,5.)
        try:
            n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=carrier.deliver)
            link=AsyncFeatureLink(n,('s','a','ego',0));a=np.ones((4,16,20),dtype=np.float16)
            link.enqueue_ready_snapshot(a,frame=0,captured_ms=0)
            n.advance_to(1);self.assertEqual(n.summary()['delivered'],0)
            n.advance_to(1000)
            self.assertEqual(link.deliveries[0]['array'].tobytes(),a.tobytes())
            self.assertEqual(link.confirmed_version,0)
        finally:carrier.close()


if __name__=='__main__':unittest.main(verbosity=2)
