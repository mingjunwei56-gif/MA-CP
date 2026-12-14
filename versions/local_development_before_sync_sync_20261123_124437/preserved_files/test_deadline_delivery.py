import unittest
from deadline_delivery import DeadlineDelivery
from incremental_codec import IncrementalSession
import numpy as np


class DeadlineTests(unittest.TestCase):
    def test_boundary_and_no_future_payload(self):
        gate=DeadlineDelivery('Synthetic boundary test only; not deployment parameters')
        gate.register(0,0,100,['a','b'])
        gate.completed(0,'a',0,100,'A')
        gate.completed(0,'b',0,101,'B')  # Offline trace can contain future arrivals.
        used,audit=gate.decide(0,100)
        self.assertEqual(used,{'a':'A'})
        self.assertEqual(audit[1]['status'],'missing_at_deadline')

    def test_late_transport_commit_preserves_next_delta(self):
        gate=DeadlineDelivery('Synthetic protocol/application separation test')
        session=IncrementalSession();key=('scene','sender','receiver',0)
        a=np.ones((2,4,4),dtype=np.float16)
        gate.register(0,0,100,[key]);used,_=gate.decide(0,100)
        self.assertEqual(used,{})
        restored,stats=session.transmit(key,a)  # Complete at logical time 110.
        record=gate.completed(0,key,stats['version'],110,restored)
        self.assertTrue(record['frame_already_decided']);self.assertFalse(record['on_time'])
        a[0,0,0]=2
        gate.register(1,100,200,[key])
        restored,stats=session.transmit(key,a)
        self.assertEqual(stats['mode'],'delta')
        gate.completed(1,key,stats['version'],150,restored)
        used,_=gate.decide(1,200)
        self.assertEqual(used[key].tobytes(),a.tobytes())
        gate.release(0);gate.release(1)

    def test_no_stale_substitution_and_invalid_inputs(self):
        gate=DeadlineDelivery('Synthetic missing message test')
        gate.register(0,0,10,['a']);gate.completed(0,'a',0,5,'old')
        gate.decide(0,10);gate.register(1,10,20,['a'])
        with self.assertRaises(ValueError):gate.decide(1,19)
        used,_=gate.decide(1,20);self.assertEqual(used,{})
        with self.assertRaises(ValueError):gate.decide(1,20)
        with self.assertRaises(ValueError):DeadlineDelivery('')


if __name__=='__main__':unittest.main(verbosity=2)
