import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;PLATFORM=HERE.parents[1]
for path in (PLATFORM,HERE.parent/'channel_interface_v1',HERE.parent/'channel_interface_udp_v1',HERE.parent/'general_comm_events_v1',HERE.parent/'general_comm_sender_b1',HERE.parent/'general_comm_flow_b2'):
    sys.path.insert(0,str(path))
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from model_bridge import select_original_latents,ModelBridge,LateOnlyFlow
from message_flow import CompleteMessageFlow
from event_network import MessageNetwork
from demand_incremental_transport import required_latent_mask


def memory(payload,sender,receiver):return payload,{}
def warp(x,affine,shape):
    grid=F.affine_grid(affine,[len(x),x.shape[1],*shape],align_corners=False).to(x)
    return F.grid_sample(x,grid,align_corners=False)


class BridgeTests(unittest.TestCase):
    def test_selector_matches_original_batched_support(self):
        rng=np.random.default_rng(303);mask=np.zeros((32,40),dtype=np.uint8);mask[10:17,11:23]=1
        affine=np.array([[.98,-.1,.2],[.1,.98,-.1]],dtype='<f8')
        raw={0:rng.normal(size=(4,16,20)).astype('<f2'),1:rng.normal(size=(8,8,10)).astype('<f2')}
        demand={'bitmap':np.packbits(mask.reshape(-1),bitorder='little'),'shape':np.array(mask.shape,dtype='<i4')}
        selected=select_original_latents(raw,demand,{'normalized_affine':affine},'cpu')
        for scale,a in raw.items():
            desired=F.interpolate(torch.from_numpy(mask).float()[None,None],size=a.shape[-2:],mode='nearest')
            expected=required_latent_mask(desired,torch.from_numpy(np.stack([affine,affine])),a.shape[-2:])[1].numpy()
            self.assertEqual(selected[scale].tobytes(),np.where(expected,a,np.float16(0)).astype(np.float16).tobytes())

    def test_received_feature_injection_matches_reference_small_model(self):
        class Compressor(torch.nn.Module):
            def __init__(self):
                super().__init__();self.encoder=torch.nn.Sequential(torch.nn.Conv2d(2,1,3,padding=1),torch.nn.ReLU())
                self.decoder=torch.nn.Sequential(torch.nn.Conv2d(1,2,3,padding=1),torch.nn.BatchNorm2d(2),torch.nn.ReLU(),torch.nn.Conv2d(2,2,3,padding=1),torch.nn.BatchNorm2d(2),torch.nn.ReLU())
        class Fusion(torch.nn.Module):
            def forward(self,x,psm,record,affine,req):return (warp(x,affine[0,0],x.shape[-2:])*req[0:1]).max(dim=0).values
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.naive_compressor_list=torch.nn.ModuleList([Compressor()]);self.fusion_net=torch.nn.ModuleList([Fusion()])
            def forward(self,d):
                c=self.naive_compressor_list[0];x=c.decoder(c.encoder(d['x']).half().float())
                return self.fusion_net[0](x,torch.zeros(2,2,16,20),torch.tensor([2]),d['affine'],d['req'])
        torch.manual_seed(303);model=Model().eval()
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=memory)
        bridge=ModelBridge(model,n,{'hash':np.zeros(64,dtype='u1')})
        bridge.raw={};bridge.capture_inputs={};bridge.late_outputs={};bridge.frame=0
        matrix=np.array([[[1.,0,0],[0,1,0]],[[1.,0,.1],[0,1,-.1]]],dtype='<f8')
        affine=torch.from_numpy(np.stack([matrix,matrix]))[None]
        req=torch.zeros(2,1,16,20);req[0,:,4:9,6:12]=1
        d=dict(cav_id_list=['ego','a'],_ego_flag=True,x=torch.randn(2,2,16,20),affine=affine,req=req)
        name='opencood.models.sub_modules.torch_transformation_utils';module=types.ModuleType(name);module.warp_affine_simple=warp
        modules={name:module}
        for parent in ('opencood','opencood.models','opencood.models.sub_modules'):modules[parent]=types.ModuleType(parent)
        try:
            with patch.dict(sys.modules,modules),torch.no_grad():
                bridge.phase='capture';reference=model(d);bridge.phase='idle'
                flow=CompleteMessageFlow(n,scene='0',sender='a',receiver='ego',session_config={'hash':np.zeros(64,dtype='u1')},
                    select_latents=lambda raw,demand,alignment:select_original_latents(raw,demand,alignment,'cpu'))
                bitmap=req[0,0].numpy().astype('u1')
                flow.capture(0,dict(receiver_pose={'pose':np.zeros(6)},sender_pose_alignment={'sender_to_receiver':np.eye(4)},
                    demand_feedback={'bitmap':np.packbits(bitmap.reshape(-1),bitorder='little'),'shape':np.array(bitmap.shape,dtype='<i4')},
                    supply_confidence_logits={'logits':np.zeros((2,16,20),dtype='<f4')},
                    request_alignment_context={'normalized_affine':matrix[1]},
                    late_detection_candidates={'decoded_boxes7':np.zeros((0,7),dtype='<f4'),'raw_logits':np.zeros(0,dtype='<f4')},
                    raw_latents={0:bridge.raw[0][1]}))
                n.advance_to(0);bridge.flows={'a':flow};bridge.views={'a':flow.view_at_deadline(0,0)}
                bridge.phase='replay';actual=model(d)
                torch.testing.assert_close(actual,reference,atol=1e-6,rtol=1e-6)
                self.assertLessEqual(bridge.max_requested_feature_difference,1e-5)
        finally:bridge.close()

    def test_late_only_supplier_has_no_feature_messages(self):
        n=MessageNetwork(datagram_bytes=1200,rate_mbps=None,carrier=memory)
        flow=LateOnlyFlow(n,scene='0',sender='a',receiver='ego',session_config={},select_latents=lambda *args:{})
        flow.capture(0,dict(receiver_pose={'pose':np.zeros(6)},sender_pose_alignment={'matrix':np.eye(4)},
            late_detection_candidates={'decoded_boxes7':np.zeros((0,7),dtype='<f4'),'raw_logits':np.zeros(0,dtype='<f4')}))
        n.advance_to(0);view=flow.view_at_deadline(0,0)
        self.assertEqual(n.summary()['delivered'],3);self.assertEqual(view['features'],{})
        self.assertIsNotNone(view['late_candidates'])


if __name__=='__main__':unittest.main(verbosity=2)
