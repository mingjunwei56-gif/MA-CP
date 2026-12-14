import sys
from pathlib import Path
import unittest
import numpy as np
P=Path(__file__).resolve().parents[1]
for path in (P.parent,P/'general_comm_events_v1',P/'general_comm_sender_b1',P/'channel_interface_v1'):
    sys.path.insert(0,str(path))
from event_network import MessageNetwork
from loss_network import LossMessageNetwork
from async_feature_link import AsyncFeatureLink


class LossTests(unittest.TestCase):
    def test_erased_update_does_not_commit_cache_or_emit_ack(self):
        seen=[]
        n=LossMessageNetwork(drop_first_feature=True,datagram_bytes=1200,rate_mbps=1,
            carrier=lambda p,s,r:(seen.append(p) or p,{}))
        link=AsyncFeatureLink(n,('scene','a','b',0))
        for f in range(2):link.enqueue_ready_snapshot(np.ones((1,2,2),dtype='f2'),frame=f,captured_ms=0)
        n.advance_to(1000)
        self.assertEqual(seen,[])
        self.assertEqual(len(n.losses),1)
        self.assertEqual(link.summary()['encoded_updates'],1)
        self.assertEqual(link.summary()['pending_snapshots'],1)
        self.assertIsNone(link.confirmed_version)
        self.assertEqual(link.deliveries,{})
        self.assertEqual(n.available(receiver='b',frame=0,deadline_ms=1000),[])

    def test_loss_does_not_block_unrelated_route(self):
        n=LossMessageNetwork(drop_first_feature=True,datagram_bytes=1200,rate_mbps=1,
            carrier=lambda p,s,r:(p,{}))
        for i in range(2):
            n.submit(kind='feature_update',sender='a',receiver='b',frame=i,payload=b'x',generated_ms=0)
        n.advance_to(100)
        self.assertEqual(n.jobs[0]['state'],'lost')
        self.assertEqual(n.jobs[1]['state'],'delivered')
        self.assertEqual(len(n.losses),1)

    def test_disabled_fault_matches_old_events(self):
        opts=dict(datagram_bytes=1200,rate_mbps=1,carrier=lambda p,s,r:(p,{}))
        a=MessageNetwork(**opts);b=LossMessageNetwork(drop_first_feature=False,**opts)
        for n in (a,b):
            n.submit(kind='feature_update',sender='a',receiver='b',frame=0,payload=b'x',generated_ms=0)
            n.advance_to(100)
        self.assertEqual(a.events,b.events)


if __name__=='__main__':unittest.main()
