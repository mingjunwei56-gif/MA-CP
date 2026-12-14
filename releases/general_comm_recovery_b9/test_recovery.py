import sys
from pathlib import Path
import unittest
import numpy as np
P=Path(__file__).resolve().parents[1]
for path in (P.parent,P/'general_comm_events_v1',P/'channel_interface_udp_v1',P/'channel_interface_v1'):
    sys.path.insert(0,str(path))
from recovery_network import RecoveryNetwork
from recovery_link import RecoveryLink


class RecoveryTests(unittest.TestCase):
    def make(self,kind=None,count=0,attempts=3):
        n=RecoveryNetwork(erase_kind=kind,erase_count=count,datagram_bytes=1200,
            rate_mbps=10,carrier=lambda p,s,r:(p,{}))
        link=RecoveryLink(n,('scene','a','b',0),retry_timeout_ms=100,max_attempts=attempts)
        return n,link

    def data(self):return np.arange(32,dtype='f2').reshape(2,4,4)

    def test_lost_data_recovers_and_next_snapshot_progresses(self):
        n,l=self.make('feature_update',1)
        a=self.data();b=a.copy();b[0,0,0]+=1
        l.enqueue(a,frame=0);l.enqueue(b,frame=1);n.advance_to(1000)
        self.assertIsNone(l.failed);self.assertEqual(l.summary()['confirmed_version'],1)
        self.assertEqual(l.summary()['attempts'],3)
        self.assertEqual(l.deliveries[1]['array'].tobytes(),b.tobytes())

    def test_lost_ack_reacks_without_double_commit(self):
        n,l=self.make('feature_ack',1);l.enqueue(self.data(),frame=0);n.advance_to(1000)
        self.assertEqual(l.summary()['duplicates'],1)
        self.assertEqual(l.summary()['receiver_commits'],1)
        self.assertEqual(l.summary()['confirmed_version'],0)
        self.assertEqual(len([j for j in n.jobs.values() if j['kind']=='feature_ack']),2)

    def test_retry_exhaustion_explicit_and_queue_bounded(self):
        n,l=self.make('feature_update',10,2);l.enqueue(self.data(),frame=0);n.advance_to(1000)
        self.assertEqual(l.failed['reason'],'retry_exhausted')
        self.assertEqual(l.summary()['attempts'],2)
        self.assertIsNone(l.sender.base)
        with self.assertRaises(RuntimeError):l.enqueue(self.data(),frame=1)
        n,l=self.make();l.max_queue=1;l.enqueue(self.data(),frame=0);l.enqueue(self.data(),frame=1)
        with self.assertRaises(BufferError):l.enqueue(self.data(),frame=2)

    def test_receiver_base_reset_requests_full_refresh(self):
        n,l=self.make();a=self.data();l.enqueue(a,frame=0);n.advance_to(10)
        l.receiver.decoder.cache.clear();b=a.copy();b[0,0,0]+=1
        l.enqueue(b,frame=1);n.advance_to(1000)
        self.assertEqual(l.summary()['full_refreshes'],1)
        self.assertEqual(l.deliveries[1]['array'].tobytes(),b.tobytes())
        self.assertEqual(l.summary()['confirmed_version'],1)

    def test_disabled_loss_no_retry_and_timer_does_not_leak(self):
        n,l=self.make();l.enqueue(self.data(),frame=0);n.advance_to(1000)
        self.assertEqual(l.summary()['attempts'],1)
        self.assertEqual(n._timers,{})
        self.assertFalse(l.summary()['outstanding'])

    def test_retries_already_queued_can_arrive_after_confirmation(self):
        n,l=self.make();n.rate_mbps=.1;l.timeout=10;l.sender.timeout=.010;l.max_attempts=10
        l.enqueue(self.data(),frame=0);n.advance_to(1000)
        self.assertIsNone(l.failed)
        self.assertEqual(l.receiver.commits,1)
        self.assertEqual(l.summary()['confirmed_version'],0)

    def test_actual_localhost_udp_recovers_erased_ack(self):
        from udp_wire import UdpCarrier
        carrier=UdpCarrier(1200,5)
        try:
            n=RecoveryNetwork(erase_kind='feature_ack',erase_count=1,datagram_bytes=1200,
                rate_mbps=10,carrier=carrier.deliver)
            l=RecoveryLink(n,('scene','a','b',0),retry_timeout_ms=100,max_attempts=3)
            l.enqueue(self.data(),frame=0);n.advance_to(1000)
            self.assertEqual(l.summary()['confirmed_version'],0)
            self.assertEqual(l.receiver.commits,1)
            self.assertEqual(l.summary()['duplicates'],1)
        finally:carrier.close()


if __name__=='__main__':unittest.main()
