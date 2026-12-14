import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from interface import WireSession,compact_candidates
from wire import Ledger


class InterfaceTests(unittest.TestCase):
    def test_feature_and_ack_use_serialized_bytes(self):
        ledger=Ledger();ledger.begin(0,0);session=WireSession(ledger)
        key=('0','a','ego',0);a=np.ones((4,8,8),dtype=np.float16)
        out,stats=session.transmit(key,a)
        self.assertEqual(out.tobytes(),a.tobytes())
        a[:,0,0]=0;out,stats=session.transmit(key,a)
        self.assertEqual(stats['mode'],'delta');self.assertEqual(out.tobytes(),a.tobytes())
        self.assertEqual([e['kind'] for e in ledger.events],['feature_update','feature_ack']*2)
        self.assertTrue(all(e['verified'] for e in ledger.events))
        session.receiver.cache.clear()
        out,stats=session.transmit(key,a)
        self.assertEqual(out.tobytes(),a.tobytes());self.assertTrue(stats['forced_refresh'])
        self.assertIn('feature_nack',[e['kind'] for e in ledger.events])

    def test_compact_candidates_preserve_scores_and_direction(self):
        module=types.ModuleType('opencood.utils.common_utils')
        def limit(x,offset,period):return x-torch.floor(x/period+offset)*period
        module.limit_period=limit
        modules={name:types.ModuleType(name) for name in ('opencood','opencood.utils')}
        modules['opencood.utils.common_utils']=module
        torch.manual_seed(303)
        boxes=torch.randn(1,16,7)
        processor=types.SimpleNamespace(params={'target_args':{'score_threshold':.2},'dir_args':{'num_bins':2,'dir_offset':.7853}},
                                        delta_to_boxes3d=lambda reg,anchor:boxes.clone())
        dataset=types.SimpleNamespace(post_processor=processor,confidence_threshold=.3,confidence_beta=.9)
        for empty in (False,True):
            logits=torch.full((1,2,2,4),-100.) if empty else torch.randn(1,2,2,4)
            prediction=dict(cls_preds=logits,reg_preds=torch.zeros(1,14,2,4),dir_preds=torch.randn(1,4,2,4))
            prob=torch.sigmoid(logits.permute(0,2,3,1));prob[prob<.3]=0;prob*=.9
            mask=prob.reshape(1,-1)>.2
            expected=boxes[0][mask[0]].clone()
            directions=prediction['dir_preds'].permute(0,2,3,1).contiguous().reshape(1,-1,2)[mask]
            if len(expected):
                labels=directions.max(-1)[1];expected[:,6]=limit(expected[:,6]-.7853,0,np.pi)+.7853+np.pi*labels.to(directions.dtype)
                expected[:,6]=limit(expected[:,6],.5,2*np.pi)
            with patch.dict(sys.modules,modules):actual,raw=compact_candidates(prediction,{'anchor_box':None},dataset)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            recovered=torch.sigmoid(raw.reshape(1,1,1,-1).permute(0,2,3,1));recovered[recovered<.3]=0;recovered*=.9
            torch.testing.assert_close(recovered.reshape(-1),prob.reshape(-1)[mask.reshape(-1)],atol=0,rtol=0)


if __name__=='__main__':unittest.main(verbosity=2)
