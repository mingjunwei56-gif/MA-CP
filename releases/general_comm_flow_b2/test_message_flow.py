import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;PLATFORM=HERE.parents[1]
for path in (PLATFORM,HERE.parent/'channel_interface_v1',HERE.parent/'channel_interface_udp_v1',HERE.parent/'general_comm_events_v1',HERE.parent/'general_comm_sender_b1'):
    sys.path.insert(0,str(path))
import unittest
import numpy as np
from event_network import MessageNetwork
from message_flow import CompleteMessageFlow
from udp_wire import UdpCarrier


def memory(payload,sender,receiver):return payload,{}
def source():
    return dict(receiver_pose={'pose':np.zeros(6,dtype='<f8')},
        sender_pose_alignment={'transform':np.eye(4,dtype='<f4')},
        demand_feedback={'mask':np.ones((8,8),dtype='u1')},
        supply_confidence_logits={'logits':np.zeros((2,8,8),dtype='<f4')},
        request_alignment_context={'affine':np.array([[1,0,0],[0,1,0]],dtype='<f4')},
        late_detection_candidates={'boxes7':np.zeros((0,7),dtype='<f4'),'logits':np.zeros(0,dtype='<f4')},
        raw_latents={0:np.ones((4,8,8),dtype='<f2')})
def selector(raw,demand,alignment):return {k:a*demand['mask'][None] for k,a in raw.items()}
def make(n,select=selector):return CompleteMessageFlow(n,scene='0',sender='a',receiver='ego',session_config={'hash':np.zeros(64,dtype='u1')},select_latents=select)


class FlowTests(unittest.TestCase):
    def test_controls_must_arrive_before_selection_and_no_future_frame_data(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=memory)
        observed=[]
        def select(raw,demand,alignment):observed.append(n.now_ms);return selector(raw,demand,alignment)
        flow=make(n,select);flow.capture(0,source())
        n.advance_to(1)
        self.assertFalse(observed);self.assertEqual(flow.view_at_deadline(0,1)['features'],{})
        n.advance_to(1000);view=flow.view_at_deadline(0,1000)
        self.assertIn(0,view['features']);self.assertIsNotNone(view['late_candidates'])
        state=flow.frames[0]
        self.assertGreaterEqual(observed[0],max(state['received'][k][1].completed_ms for k in ('demand_feedback','request_alignment_context')))
        self.assertEqual(flow.view_at_deadline(0,1)['features'],{})

    def test_cross_frame_backlog_uses_delivered_ack(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=memory);flow=make(n)
        flow.capture(0,source());n.advance_to(1)
        b=source();b['raw_latents'][0][0,0,0]=2;flow.capture(1,b)
        n.advance_to(1000);link=flow.links[0]
        self.assertEqual(link.summary()['acknowledged_updates'],2)
        self.assertEqual(link.encodings[1]['base_version'],0)
        self.assertGreaterEqual(link.encodings[1]['encoded_ms'],link.acknowledgements[0]['ack_completed_ms'])
        self.assertEqual(flow.view_at_deadline(1,1000)['features'][0]['array'][0,0,0],2)
        self.assertEqual(sum(e['kind']=='session_config' for e in n.events),1)
        self.assertTrue(all(n.jobs[d]['completed_ms']<=e['tx_start_ms'] for e in n.events for d in e['dependencies']))

    def test_confidence_dependency_blocks_fusion_even_with_received_feature(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=memory);flow=make(n)
        flow.capture(0,source());n.advance_to(0)
        state=flow.frames[0];arrays,receipt=state['received']['supply_confidence_logits']
        from dataclasses import replace
        state['received']['supply_confidence_logits']=(arrays,replace(receipt,completed_ms=1))
        self.assertEqual(flow.view_at_deadline(0,0)['features'],{})
        self.assertIsNotNone(flow.view_at_deadline(0,0)['late_candidates'])

    def test_all_nine_kinds_with_real_udp(self):
        carrier=UdpCarrier(1200,5.)
        try:
            n=MessageNetwork(datagram_bytes=1200,rate_mbps=1,carrier=carrier.deliver);flow=make(n)
            flow.capture(0,source());n.advance_to(1000)
            self.assertEqual(len({e['kind'] for e in n.events}),9)
            self.assertEqual(n.summary()['delivered'],9)
            self.assertEqual(flow.links[0].confirmed_version,0)
        finally:carrier.close()


if __name__=='__main__':unittest.main(verbosity=2)
