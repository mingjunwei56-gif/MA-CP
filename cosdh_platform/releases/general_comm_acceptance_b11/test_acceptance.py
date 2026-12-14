import unittest
import types
import torch
from acceptance_checks import check_predictions,check_recovery


class AcceptanceTests(unittest.TestCase):
    def test_prediction_check_accepts_identity_rejects_change(self):
        a={k:torch.ones(2) for k in ('pred_box_tensor','pred_score','gt_box_tensor')}
        self.assertEqual(check_predictions(a,a),0)
        b=dict(a);b['pred_score']=torch.zeros(2)
        with self.assertRaises(AssertionError):check_predictions(a,b)

    def test_fault_must_retry_and_confirm_later_version(self):
        link=types.SimpleNamespace(failed=None,current=None,queue=[],events=[{'kind':'confirmed'}]*10,
            summary=lambda:dict(attempts=11,confirmed_version=9))
        flow=types.SimpleNamespace(links={0:link},failures=[],session_failed=False,
            control_transfers=[dict(confirmed=True,failed=False)])
        used=[dict(frame=f,excluded_remote_agents=int(f==0)) for f in range(10)]
        r=check_recovery(types.SimpleNamespace(losses=[{}]),{'a':flow},used,10,'feature_loss')
        self.assertEqual(r['feature_retries'],1)
        link.current={}
        with self.assertRaises(AssertionError):check_recovery(types.SimpleNamespace(losses=[{}]),{'a':flow},used,10,'feature_loss')


if __name__=='__main__':unittest.main()
