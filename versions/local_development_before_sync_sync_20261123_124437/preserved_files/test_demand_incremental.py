import unittest
import numpy as np
import torch
import torch.nn.functional as F
from demand_incremental_transport import serialize_request,required_latent_mask,DemandIncrementalTransport


class DependencyTests(unittest.TestCase):
    def test_request_bitmap(self):
        original=np.random.default_rng(303).integers(0,2,size=(7,13),dtype=np.uint8)
        restored,size=serialize_request(original,12)
        np.testing.assert_array_equal(original,restored)
        self.assertEqual(size,16+(7*13+7)//8)

    def test_decoder_halo_and_warp_preserve_requested_region(self):
        torch.manual_seed(303)
        decoder=torch.nn.Sequential(torch.nn.Conv2d(2,3,3,padding=1),torch.nn.BatchNorm2d(3),
                torch.nn.ReLU(),torch.nn.Conv2d(3,4,3,padding=1),torch.nn.BatchNorm2d(4),torch.nn.ReLU()).eval()
        latent=torch.randn(2,2,16,20).half().float()
        for request in (torch.zeros(1,1,16,20),torch.ones(1,1,16,20),torch.zeros(1,1,16,20)):
            if request.sum()==0:request[:,:,5:8,6:9]=1
            affine=torch.tensor([[[1.,0,.15],[0,1,-.1]],[[.98,-.1,.2],[.1,.98,-.2]]])
            mask=required_latent_mask(request,affine,(16,20))
            sparse=latent*mask
            with torch.no_grad():
                full=decoder(latent);reduced=decoder(sparse)
                grid=F.affine_grid(affine,full.shape,align_corners=False)
                a=F.grid_sample(full,grid,align_corners=False)*request
                b=F.grid_sample(reduced,grid,align_corners=False)*request
                torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)

    def test_empty_request_needs_no_latents(self):
        mask=required_latent_mask(torch.zeros(1,1,8,8),torch.tensor([[[1.,0,0],[0,1,0]]]),(8,8))
        self.assertFalse(mask.any())

    def test_model_hooks_and_request_changes(self):
        import sys,types
        from unittest.mock import patch
        def warp(x,m,size):
            grid=F.affine_grid(m,[len(x),x.shape[1],*size],align_corners=False)
            return F.grid_sample(x,grid,align_corners=False)
        class MaxFusion(torch.nn.Module):pass
        class Fusion(torch.nn.Module):
            def __init__(self):
                super().__init__();self.fully=False;self.fuse_modules=MaxFusion()
            def forward(self,x,psm,record,affine,req):
                return (warp(x,affine[0,0],x.shape[-2:])*req[0:1]).max(dim=0).values
        class Compressor(torch.nn.Module):
            def __init__(self):
                super().__init__();self.encoder=torch.nn.Sequential(torch.nn.Conv2d(2,1,3,padding=1),torch.nn.ReLU())
                self.decoder=torch.nn.Sequential(torch.nn.Conv2d(1,2,3,padding=1),torch.nn.BatchNorm2d(2),torch.nn.ReLU(),
                        torch.nn.Conv2d(2,2,3,padding=1),torch.nn.BatchNorm2d(2),torch.nn.ReLU())
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.naive_compressor_list=torch.nn.ModuleList([Compressor()]);self.fusion_net=torch.nn.ModuleList([Fusion()])
            def forward(self,d):
                c=self.naive_compressor_list[0];x=c.decoder(c.encoder(d['x']).half().float())
                return self.fusion_net[0](x,torch.zeros(2,2,16,20),torch.tensor([2]),d['affine'],d['req'])
        name='opencood.models.sub_modules.torch_transformation_utils'
        module=types.ModuleType(name);module.warp_affine_simple=warp
        modules={name:module}
        for parent in ('opencood','opencood.models','opencood.models.sub_modules'):modules[parent]=types.ModuleType(parent)
        torch.manual_seed(303);model=Model().eval();adapter=DemandIncrementalTransport(model)
        d=dict(cav_id_list=['ego_id','sender_id'],_ego_flag=True,x=torch.randn(2,2,16,20),
               affine=torch.tensor([[[[[1.,0,0],[0,1,0]],[[1.,0,.1],[0,1,-.1]]],
                                     [[[1.,0,-.1],[0,1,.1]],[[1.,0,0],[0,1,0]]]]]))
        with patch.dict(sys.modules,modules),torch.no_grad():
            for frame in range(2):
                d['req']=torch.zeros(2,1,16,20);d['req'][0,:,3+frame:6+frame,7:10]=1
                adapter.begin_frame(frame,0);adapter.enabled=False;expected=model(d)
                adapter.enabled=True;actual=model(d)
                torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        self.assertEqual(adapter.totals['messages'],2)
        self.assertEqual(adapter.totals['demand_request_messages'],2)
        self.assertLess(adapter.totals['required_latent_positions'],adapter.totals['all_latent_positions'])
        self.assertEqual(adapter.events[0]['sender'],'sender_id')
        with patch.dict(sys.modules,modules),torch.no_grad():
            adapter.deadline_audit='all_on_time';adapter.begin_frame(2,0)
            adapter.enabled=False;expected=model(d)
            adapter.enabled=True;actual=model(d)
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
            self.assertTrue(adapter.events[-1]['deadline_audit_used'])
            adapter.deadline_audit='first_late';adapter.begin_frame(3,0)
            actual=model(d)
            self.assertFalse(adapter.events[-1]['deadline_audit_used'])
            self.assertTrue(torch.isfinite(actual).all())
        adapter.close()


if __name__=='__main__':unittest.main()
