import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
for path in (HERE.parents[1],HERE.parent/'channel_interface_v1',
             HERE.parent/'general_comm_events_v1',HERE.parent/'general_comm_sender_b1',
             HERE.parent/'general_comm_flow_b2',HERE.parent/'general_comm_model_b3'):
    sys.path.insert(0,str(path))
import torch
from frame_model_bridge import FrameModelBridge
from event_network import MessageNetwork


class FrameBridgeTests(unittest.TestCase):
    def test_two_captures_restore_correct_frame_before_detection(self):
        class Model(torch.nn.Module):
            naive_compressor_list=[]
            def forward(self,content):return {'value':content['value']}
        class Dataset:
            params={'comm_range':70}
            def post_process(self,contents,outputs):
                value=outputs['ego']['value']
                return value,value,contents['ego']['value']
        net=MessageNetwork(datagram_bytes=1200,rate_mbps=None,
                           carrier=lambda p,s,r:(p,{}))
        bridge=FrameModelBridge(Model(),net,{})
        def capture(batch,model,dataset):
            bridge.ego_ids=['ego']
            bridge.capture_inputs={0:(torch.zeros(1,1,2,2),torch.zeros(1,2,2,2),
                torch.zeros(1,1,1,2,3),torch.zeros(1,1,2,2))}
            return {'frame_value':batch['ego']['value']}
        tools=types.ModuleType('opencood.tools')
        tools.inference_utils=types.SimpleNamespace(inference_late_fusion=capture)
        try:
            with patch.dict(sys.modules,{'opencood':types.ModuleType('opencood'),'opencood.tools':tools}):
                dataset=Dataset()
                for frame in (0,1):
                    bridge.capture_frame({'ego':{'value':frame,'cav_id_list':['ego']}},dataset,frame,0)
                self.assertEqual(len(bridge.contexts),2)
                reference,result=bridge.detect_frame(0,0)
                self.assertEqual(reference['frame_value'],0)
                self.assertEqual(result['pred_box_tensor'],0)
                self.assertEqual(list(bridge.contexts),[1])
                reference,result=bridge.detect_frame(1,0)
                self.assertEqual(result['gt_box_tensor'],1)
                self.assertEqual(bridge.contexts,{})
        finally:bridge.close()

    def test_finite_rate_is_not_silently_accepted_by_unlimited_audit(self):
        net=MessageNetwork(datagram_bytes=1200,rate_mbps=1,
                           carrier=lambda p,s,r:(p,{}))
        with self.assertRaisesRegex(ValueError,'unlimited'):
            FrameModelBridge(None,net,{})


if __name__=='__main__':unittest.main()
