import sys
import unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]
for path in (P.parent,P/'general_comm_events_v1',P/'general_comm_flow_b2',P/'general_comm_sender_b1',P/'channel_interface_v1',P/'channel_interface_udp_v1',P/'general_comm_recovery_b9',P/'general_comm_model_b3',P/'general_comm_budget_b5'):
    sys.path.insert(0,str(path))
from recovery_network import RecoveryNetwork
from reliable_flow import ReliableFlow


def bundle():
    return dict(receiver_pose={'pose':np.zeros(6)},sender_pose_alignment={'sender_to_receiver':np.eye(4)},
        demand_feedback={'bitmap':np.ones(1,dtype='u1')},supply_confidence_logits={'logits':np.ones((2,2,2),dtype='f4')},
        request_alignment_context={'normalized_affine':np.eye(2,3)},
        late_detection_candidates={'decoded_boxes7':np.zeros((1,7),dtype='f4'),'raw_logits':np.ones(1,dtype='f4')},
        raw_latents={s:np.ones((1,2,2),dtype='f2') for s in range(3)})


class ReliableFlowTests(unittest.TestCase):
    def make(self,kind=None,count=0,carrier=None):
        n=RecoveryNetwork(erase_kind=kind,erase_count=count,datagram_bytes=1200,rate_mbps=10,
            carrier=carrier or (lambda p,s,r:(p,{})))
        f=ReliableFlow(n,retry_timeout_ms=50,max_attempts=3,scene='s',sender='a',receiver='ego',
            session_config={'hash':np.zeros(64,dtype='u1')},select_latents=lambda raw,demand,alignment:raw)
        return n,f

    def test_each_control_loss_recovers_without_duplicate_application(self):
        for kind in ('receiver_pose','sender_pose_alignment','session_config','demand_feedback',
                     'supply_confidence_logits','request_alignment_context','late_detection_candidates','control_ack'):
            with self.subTest(kind=kind):
                n,f=self.make(kind,1);f.capture(0,bundle());n.advance_to(1000)
                v=f.view_at_deadline(0,1000)
                self.assertEqual(len(v['features']),3)
                self.assertIsNotNone(v['late_candidates'])
                self.assertEqual(len(f.controls),7)
                self.assertTrue(all(t['confirmed'] for t in f.control_transfers))
                self.assertEqual(f.failures,[])

    def test_feature_and_ack_loss_recover_next_frame(self):
        for kind in ('feature_update','feature_ack'):
            with self.subTest(kind=kind):
                n,f=self.make(kind,1);f.capture(0,bundle());n.advance_to(200)
                f.capture(1,bundle());n.advance_to(1000)
                self.assertEqual(len(f.view_at_deadline(1,1000)['features']),3)
                self.assertTrue(all(l.summary()['confirmed_version']==1 for l in f.links.values()))

    def test_permanent_demand_loss_excludes_features_but_preserves_late(self):
        n,f=self.make('demand_feedback',100);f.capture(0,bundle());n.advance_to(1000)
        v=f.view_at_deadline(0,1000)
        self.assertEqual(v['features'],{});self.assertIsNotNone(v['late_candidates'])
        self.assertEqual(f.frames[0]['selection_ms'],None)
        self.assertTrue(any(x['kind']=='demand_feedback' for x in f.failures))

    def test_session_exhaustion_is_explicit_for_future_frames(self):
        n,f=self.make('session_config',100);f.capture(0,bundle());n.advance_to(300)
        f.capture(1,bundle());n.advance_to(1000)
        self.assertTrue(f.session_failed)
        self.assertEqual(f.view_at_deadline(1,1000)['features'],{})
        self.assertIsNone(f.view_at_deadline(1,1000)['late_candidates'])
        self.assertEqual(f._session_waiters,[])

    def test_late_recovery_never_makes_old_deadline_usable(self):
        n,f=self.make('feature_update',1);f.capture(0,bundle());n.advance_to(1000)
        self.assertEqual(len(f.view_at_deadline(0,1000)['features']),3)
        self.assertEqual(f.view_at_deadline(0,0)['features'],{})

    def test_permanent_feature_loss_explicit_degradation_without_abort(self):
        n,f=self.make('feature_update',100);f.capture(0,bundle());n.advance_to(300)
        self.assertTrue(all(l.failed is not None for l in f.links.values()))
        f.capture(1,bundle());n.advance_to(1000)
        self.assertEqual(f.view_at_deadline(1,1000)['features'],{})
        self.assertIsNotNone(f.view_at_deadline(1,1000)['late_candidates'])
        self.assertEqual(sum(x['kind']=='feature_update' for x in f.failures),3)

    def test_late_only_adapter_uses_control_recovery(self):
        from reliable_model_bridge import ReliableLateFlow
        n,_=self.make('late_detection_candidates',1)
        f=ReliableLateFlow(n,retry_timeout_ms=50,max_attempts=3,scene='s',sender='a',receiver='ego',
            session_config={},select_latents=lambda *args:{})
        b=bundle();f.capture(0,{k:b[k] for k in ('receiver_pose','sender_pose_alignment','late_detection_candidates')})
        n.advance_to(1000)
        self.assertIsNotNone(f.view_at_deadline(0,1000)['late_candidates'])
        self.assertEqual(f.links,{})

    def test_full_flow_real_udp_with_ack_loss_and_byte_ledger(self):
        from udp_wire import UdpCarrier
        c=UdpCarrier(1200,5)
        try:
            n,f=self.make('control_ack',1,c.deliver);f.capture(0,bundle());n.advance_to(1000)
            self.assertEqual(len(f.view_at_deadline(0,1000)['features']),3)
            self.assertEqual(len(n.losses),1)
            self.assertTrue(any(j['kind']=='control_ack' for j in n.jobs.values()))
            self.assertTrue(all(j['udp_payload_bytes']==j['application_bytes']+28*j['udp_datagrams'] for j in n.jobs.values()))
        finally:c.close()


if __name__=='__main__':unittest.main()
