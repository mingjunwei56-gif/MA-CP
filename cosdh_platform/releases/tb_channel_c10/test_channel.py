import unittest
from audit_channel import session

class ChannelTests(unittest.TestCase):
    def test_no_erasure_exact(self):
        for tbs in (161,421):
            r=session(tbs,0.,303)
            self.assertTrue(r['verified']);self.assertEqual(r['stats']['tb_erased'],0)
            self.assertEqual(r['receiver_commits'],1);self.assertEqual(r['retransmissions'],0)
    def test_all_erased_no_false_delivery(self):
        r=session(161,1.,303)
        self.assertTrue(r['pending']);self.assertFalse(r['verified'])
        self.assertEqual(r['receiver_commits'],0);self.assertEqual(r['stats']['ack_messages_generated'],0)
        self.assertEqual(r['stats']['data_attempts'],3)
    def test_seed_reproducible(self):
        self.assertEqual(session(421,.05,303),session(421,.05,303))

if __name__=='__main__':unittest.main()
