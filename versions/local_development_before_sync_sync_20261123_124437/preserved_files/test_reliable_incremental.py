import unittest
import numpy as np
from reliable_incremental import Sender,ReceiverEndpoint,AckLossAuditSession


class EndpointTests(unittest.TestCase):
    def test_audit_adapter_single_injection_across_scene_resets(self):
        control={};a=np.ones((2,4,4),dtype=np.float16)
        session=AckLossAuditSession(control);key=('scene','a','b',0)
        out,first=session.transmit(key,a)
        self.assertEqual(out.tobytes(),a.tobytes())
        self.assertEqual(first['audit_ack_drops'],1)
        self.assertEqual(first['data_bytes'],2*first['full_reference_bytes'])
        self.assertEqual(first['ack_bytes'],40)
        a[0,0,0]=2;out,second=session.transmit(key,a)
        self.assertEqual(second['audit_ack_drops'],0)
        self.assertEqual(second['mode'],'delta')
        session=AckLossAuditSession(control)
        out,third=session.transmit(('scene2','a','b',0),a)
        self.assertEqual(third['audit_ack_drops'],0)

    def test_ack_loss_timeout_duplicate_and_next_delta(self):
        key=('scene','a','b',0);s=Sender(key,.1);r=ReceiverEndpoint(key)
        a=np.ones((2,4,4),dtype=np.float16);s.prepare(a)
        first=s.poll(0);out,ack=r.receive(first)  # Deliberately drop ACK.
        self.assertEqual(out.tobytes(),a.tobytes());self.assertIsNone(s.base)
        self.assertIsNone(s.poll(.05))
        retry=s.poll(.11);self.assertEqual(first,retry)
        out,ack=r.receive(retry);self.assertIsNone(out)
        self.assertTrue(s.feedback(ack));self.assertEqual(r.commits,1)
        self.assertEqual(s.sent_bytes,2*len(first));self.assertEqual(s.retransmissions,1)
        a[0,0,0]=2;s.prepare(a);out,ack=r.receive(s.poll(.12))
        self.assertEqual(out.tobytes(),a.tobytes());self.assertTrue(s.feedback(ack))

    def test_data_loss_cache_reset_and_stale_ack(self):
        key=('scene','a','b',0);s=Sender(key,.1);r=ReceiverEndpoint(key)
        a=np.ones((2,4,4),dtype=np.float16);s.prepare(a)
        s.poll(0)  # Drop data: receiver is not called.
        self.assertFalse(r.decoder.cache)
        out,old_ack=r.receive(s.poll(.11));self.assertTrue(s.feedback(old_ack))
        r=ReceiverEndpoint(key)  # Restart receiver, losing its cache.
        a[:,0,0]=0;s.prepare(a)
        self.assertFalse(s.feedback(old_ack))
        out,nack=r.receive(s.poll(.12));self.assertIsNone(out)
        self.assertFalse(s.feedback(nack))
        out,ack=r.receive(s.poll(.13))
        self.assertEqual(out.tobytes(),a.tobytes());self.assertTrue(s.feedback(ack))


if __name__=='__main__':unittest.main(verbosity=2)
