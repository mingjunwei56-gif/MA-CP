import unittest
import numpy as np
from udp_incremental_session import UdpIncrementalSession


class SessionTests(unittest.TestCase):
    def test_features_recovery_and_scene_reset(self):
        control={};session=UdpIncrementalSession(1200,.2,control)
        a=np.ones((4,96,352),dtype=np.float16);key=('scene','a','b',0)
        out,s=session.transmit(key,a)
        self.assertEqual(a.tobytes(),out.tobytes())
        self.assertEqual(s['udp_ack_suppressed'],1)
        self.assertGreaterEqual(s['udp_retransmissions'],1)
        self.assertGreater(s['udp_data_payload_bytes'],s['data_bytes'])
        a[0,0,0]=2;out,s=session.transmit(key,a)
        self.assertEqual(s['mode'],'delta');self.assertEqual(s['udp_ack_suppressed'],0)
        self.assertEqual(a.tobytes(),out.tobytes())
        session=UdpIncrementalSession(1200,.2,control)
        out,s=session.transmit(('scene2','a','b',0),a)
        self.assertEqual(s['udp_ack_suppressed'],0)


if __name__=='__main__':unittest.main(verbosity=2)
