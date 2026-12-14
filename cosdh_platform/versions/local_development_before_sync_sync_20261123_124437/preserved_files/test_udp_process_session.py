import unittest
import numpy as np
from udp_process_session import ProcessUdpSession


class ProcessTests(unittest.TestCase):
    def test_receiver_independent_cache_and_ack_recovery(self):
        session=ProcessUdpSession(1200,.2,{})
        try:
            a=np.ones((4,96,352),dtype=np.float16);key=('s','a','b',0)
            out,stats=session.transmit(key,a)
            self.assertEqual(out.tobytes(),a.tobytes())
            self.assertEqual(stats['udp_ack_suppressed'],1)
            a[0,0,0]=2;out,stats=session.transmit(key,a)
            self.assertEqual(stats['mode'],'delta')
            self.assertEqual(out.tobytes(),a.tobytes())
        finally:session.close()
        self.assertFalse(session.worker.is_alive())


if __name__=='__main__':unittest.main(verbosity=2)
