import unittest
import numpy as np
from incremental_codec import IncrementalSession,Receiver,encode


class CodecTests(unittest.TestCase):
    def test_changes_zero_deletions_and_signed_zero(self):
        s=IncrementalSession();key=('scene0','sender','receiver',0)
        a=np.ones((4,3,5),dtype=np.float16)
        _,first=s.transmit(key,a);self.assertEqual(first['mode'],'full')
        _,same=s.transmit(key,a);self.assertEqual(same['positions'],0);self.assertEqual(same['mode'],'delta')
        a[:,1,2]=0;a[0,0,0]=-0.
        b,stats=s.transmit(key,a)
        self.assertEqual(stats['positions'],2);self.assertEqual(b.tobytes(),a.tobytes())
        b,stats=s.transmit(key,np.zeros_like(a))
        self.assertEqual(stats['mode'],'full');self.assertFalse(b.any())

    def test_cache_loss_shape_and_links(self):
        s=IncrementalSession();a=np.ones((2,4,4),dtype=np.float16)
        s.transmit(('a','b',0),a);s.receiver.cache.clear()
        _,stats=s.transmit(('a','b',0),a);self.assertTrue(stats['forced_refresh']);self.assertEqual(stats['mode'],'full')
        for key in [('a','c',0),('a','b',1)]:
            _,stats=s.transmit(key,a);self.assertEqual(stats['mode'],'full')
        _,stats=s.transmit(('a','b',0),np.ones((3,4,4),dtype=np.float16));self.assertEqual(stats['mode'],'full')

    def test_receiver_rejects_bad_base_corruption_replay(self):
        key=('a','b',0);a=np.ones((2,4,4),dtype=np.float16)
        full,_=encode(key,a,0);r=Receiver();r.receive(key,full)
        with self.assertRaises(ValueError):r.receive(key,full)
        a[0,0,0]=2
        delta,_=encode(key,a,1,(0,np.ones_like(a)))
        with self.assertRaises(ValueError):Receiver().receive(key,delta)
        damaged=bytearray(delta);damaged[-1]^=1
        with self.assertRaises(ValueError):r.receive(key,bytes(damaged))
        self.assertEqual(r.cache[key][0],0)  # Failed update is atomic.
        with self.assertRaises(ValueError):r.receive(('wrong','route',0),delta)
        r.receive(key,delta)

    def test_random_sequence_and_size_bound(self):
        rng=np.random.default_rng(303);s=IncrementalSession();a=np.zeros((8,10,12),dtype=np.float16)
        for frame in range(30):
            idx=rng.choice(120,7,replace=False);a.reshape(8,-1)[:,idx]=rng.normal(size=(8,7)).astype(np.float16)
            restored,stats=s.transmit(('s','r',0),a)
            self.assertEqual(restored.tobytes(),a.tobytes())
            self.assertLessEqual(stats['data_bytes'],stats['full_reference_bytes'])
            self.assertEqual(stats['total_application_bytes'],stats['data_bytes']+stats['ack_bytes'])


if __name__=='__main__':unittest.main()
