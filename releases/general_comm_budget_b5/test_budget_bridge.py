import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
for path in (HERE.parents[1],HERE.parent/'channel_interface_v1',HERE.parent/'general_comm_events_v1',HERE.parent/'general_comm_sender_b1',HERE.parent/'general_comm_flow_b2',HERE.parent/'general_comm_model_b3'):
    sys.path.insert(0,str(path))
import torch
from budget_model_bridge import BudgetModelBridge


class BudgetBridgeTests(unittest.TestCase):
    def bridge(self,available):
        bridge=object.__new__(BudgetModelBridge)
        bridge.phase='replay';bridge.is_ego=True;bridge.frame=0
        bridge.ego_ids=['ego','sender'];bridge.max_requested_feature_difference=0.;bridge.used_counts=[]
        affine=torch.tensor([[1.,0,0],[0,1,0]])[None,None,None].repeat(1,2,2,1,1)
        x=torch.ones(2,1,3,3);x[1]=99
        psm=torch.zeros(2,2,3,3);req=torch.ones(2,1,3,3)
        bridge.capture_inputs={0:(x.clone(),psm.clone(),affine.clone(),req.clone())}
        bridge.views={'sender':{'features':{0:{}} if available else {},'confidence':{'logits':psm[1].numpy()}}}
        bridge.network=types.SimpleNamespace(now_ms=100)
        receipt=types.SimpleNamespace(completed_ms=50)
        bridge.flows={'sender':types.SimpleNamespace(frames={0:{'received':{'request_alignment_context':({'normalized_affine':affine[0,0,1].numpy()},receipt)}}})}
        return bridge,(x,psm,torch.tensor([2]),affine,req)

    def test_missing_agent_removed_even_if_decoder_output_nonzero(self):
        bridge,inputs=self.bridge(False)
        name='opencood.models.sub_modules.torch_transformation_utils'
        module=types.ModuleType(name);module.warp_affine_simple=lambda x,a,s:x
        with patch.dict(sys.modules,{name:module}):actual=bridge._fusion(inputs,0)
        self.assertEqual(actual[0].shape[0],1)
        self.assertEqual(actual[1].shape[0],1)
        self.assertEqual(tuple(actual[3].shape[1:3]),(1,1))
        self.assertEqual(actual[2].tolist(),[1])
        self.assertEqual(bridge.used_counts[0]['excluded_remote_agents'],1)

    def test_received_agent_retained_and_checked(self):
        bridge,inputs=self.bridge(True)
        name='opencood.models.sub_modules.torch_transformation_utils'
        module=types.ModuleType(name);module.warp_affine_simple=lambda x,a,s:x
        with patch.dict(sys.modules,{name:module}):actual=bridge._fusion(inputs,0)
        torch.testing.assert_close(actual[0],inputs[0])
        self.assertEqual(bridge.used_counts[0]['remote_agents'],1)
        self.assertEqual(bridge.max_requested_feature_difference,0)


if __name__=='__main__':unittest.main()
