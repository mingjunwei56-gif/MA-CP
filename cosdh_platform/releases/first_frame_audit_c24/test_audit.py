import unittest
from audit_frame import analyze

class FirstFrameTests(unittest.TestCase):
    def test_active_prerequisite_and_not_received(self):
        plans=[dict(message_id=0,frame=0,kind='receiver_pose',first_grant_ms=0.,last_tb_finish_ms=.5,tb_count=1),
               dict(message_id=1,frame=0,kind='supply_confidence_logits',first_grant_ms=.5,last_tb_finish_ms=200.,tb_count=399)]
        events=[dict(message_id=0,completed_ms=.5,dependencies=[],tx_start_ms=0.)]
        r=analyze(plans,events,100.)
        self.assertEqual(r['active_service_at_deadline'][0]['kind'],'supply_confidence_logits')
        self.assertEqual(r['prerequisites'][0]['received_by_cut'],1)
        self.assertIn('late_detection_candidates',r['missing_by_deadline'])
    def test_receipt_mismatch_rejected(self):
        plan=dict(message_id=0,frame=0,kind='receiver_pose',first_grant_ms=0.,last_tb_finish_ms=1.,tb_count=2)
        with self.assertRaises(ValueError):analyze([plan],[dict(message_id=0,completed_ms=.5,dependencies=[],tx_start_ms=0.)],100.)

if __name__=='__main__':unittest.main()
