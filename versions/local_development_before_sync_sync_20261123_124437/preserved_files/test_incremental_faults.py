"""Deterministic protocol fault audit; no detector, radio model or core edits."""
import unittest
import numpy as np
from incremental_codec import Receiver, encode, ACK, checksum, route_id, CacheBaseMismatch


class FaultLink:
    """Stop-and-wait prototype: one immutable pending message per link.

    Duplicate delivery reissues ACK only for an identical committed message.
    Recovery is immediate for this audit; no timeout/delay claim is made.
    """
    def __init__(self):
        self.key=('scene','sender','receiver',0)
        self.receiver=Receiver();self.base=None;self.pending=None
        self.committed=None;self.next_version=0
        self.data_bytes=0;self.feedback_bytes=0;self.nacks=0

    def prepare(self,a):
        if self.pending is not None:raise ValueError('Pending message must finish first')
        a=a.copy();version=self.next_version;self.next_version+=1
        message,_=encode(self.key,a,version,self.base)
        self.pending=(a,version,message)

    def attempt(self,drop_data=False,drop_ack=False):
        a,version,message=self.pending
        self.data_bytes+=len(message)
        if drop_data:return False
        if self.committed==message and self.key in self.receiver.cache:
            # Only exact retransmission of the currently committed version.
            cached_version,cached=self.receiver.cache[self.key]
            if cached_version!=version or cached.tobytes()!=a.tobytes():
                raise AssertionError('Duplicate state mismatch')
            ack=ACK.pack(b'CA01',route_id(self.key),version,checksum(a))
        else:
            try:
                restored,ack=self.receiver.receive(self.key,message)
            except CacheBaseMismatch as error:
                self.feedback_bytes+=len(error.reply);self.nacks+=1
                full,_=encode(self.key,a,version,None)
                self.pending=(a,version,full)
                return False
            assert restored.tobytes()==a.tobytes()
            self.committed=message
        self.feedback_bytes+=len(ack)
        if drop_ack:return False
        assert ACK.unpack(ack)==(b'CA01',route_id(self.key),version,checksum(a))
        self.base=(version,a.copy());self.pending=None
        return True


class FaultTests(unittest.TestCase):
    def test_data_loss_does_not_advance_either_cache(self):
        s=FaultLink();a=np.ones((2,4,4),dtype=np.float16);s.prepare(a)
        size=len(s.pending[2])
        self.assertFalse(s.attempt(drop_data=True))
        self.assertIsNone(s.base);self.assertFalse(s.receiver.cache)
        self.assertTrue(s.attempt())
        self.assertEqual(s.data_bytes,2*size)

    def test_ack_loss_retransmission_is_idempotent(self):
        s=FaultLink();a=np.ones((2,4,4),dtype=np.float16);s.prepare(a)
        self.assertFalse(s.attempt(drop_ack=True));self.assertIsNone(s.base)
        self.assertEqual(s.receiver.cache[s.key][0],0)
        with self.assertRaises(ValueError):s.prepare(a)
        self.assertTrue(s.attempt());self.assertEqual(s.base[0],0)
        self.assertEqual(s.feedback_bytes,2*ACK.size)
        a[0,1,1]=2;s.prepare(a);self.assertTrue(s.attempt())
        self.assertEqual(s.base[0],1)

    def test_receiver_cache_loss_nack_full_recovery(self):
        s=FaultLink();a=np.ones((2,4,4),dtype=np.float16)
        s.prepare(a);self.assertTrue(s.attempt());s.receiver.cache.clear()
        a[:,0,0]=0;s.prepare(a)
        self.assertFalse(s.attempt());self.assertEqual(s.nacks,1)
        self.assertEqual(s.base[0],0)
        self.assertTrue(s.attempt())
        self.assertEqual(s.receiver.cache[s.key][1].tobytes(),a.tobytes())


if __name__=='__main__':unittest.main(verbosity=2)
