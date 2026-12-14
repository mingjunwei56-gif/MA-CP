import unittest
from audit_recovery import run_case


class RecoveryTests(unittest.TestCase):
    def test_clean_and_recoverable_faults(self):
        for tbs in (161,421):
            for fault in ('clean','first_data_tb','first_ack_tb'):
                with self.subTest(tbs=tbs,fault=fault):
                    r=run_case(tbs,fault)
                    self.assertEqual(r['verified_snapshots'],2)
                    self.assertEqual(r['receiver_commits'],2)
                    self.assertFalse(r['pending'])
                    self.assertEqual(r['retransmissions'],int(fault!='clean'))
                    self.assertEqual(r['ledger']['tb_erased'],int(fault!='clean'))
                    self.assertEqual(r['ledger']['duplicate_commits'],int(fault=='first_ack_tb'))
                    self.assertEqual(sum(e['event']=='no_complete_message_no_ack' for e in r['events']),int(fault=='first_data_tb'))

    def test_persistent_loss_bounded_without_false_ack(self):
        for tbs in (161,421):
            r=run_case(tbs,'persistent_data')
            self.assertEqual(r['verified_snapshots'],0)
            self.assertEqual(r['receiver_commits'],0)
            self.assertEqual(r['ledger']['data_attempts'],3)
            self.assertEqual(r['ledger']['tb_erased'],3)
            self.assertTrue(r['pending'])


if __name__=='__main__':unittest.main()
