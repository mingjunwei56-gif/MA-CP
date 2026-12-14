"""Meaningful wire, robust-estimation and local-feature integration checks."""
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np
from anchors import propose,encode_summary,decode_summary,encode_correction,decode_correction
from registration import matrix,project,register


def fixture():
    rng=np.random.default_rng(12)
    target=rng.uniform(-12,12,size=(60,2))
    desc=rng.normal(size=(60,16))
    desc/=np.linalg.norm(desc,axis=1,keepdims=True)
    truth=matrix([8.,-3.,np.deg2rad(12.)])
    source=project(target,np.linalg.inv(truth))
    noisy=matrix([.35,-.2,np.deg2rad(.8)])@truth
    return target,desc,source,truth,noisy


class AnchorTests(unittest.TestCase):
    def test_quantized_wire_recovers_partial_overlap_and_ignores_outliers(self):
        target,desc,source,truth,noisy=fixture()
        blob=encode_summary(target[:45],desc[:45],receiver_id='B',frame=8,time_ms=800,feature_id='frozen26')
        _,xy,qd=decode_summary(blob,receiver_id='B',frame=8,feature_id='frozen26')
        # Ten descriptors deliberately point at inconsistent nearby positions,
        # so spatial gating alone cannot remove these false correspondences.
        xy[:10]+=[1.4,.5]
        #15 source-only anchors remain;20 target-only distractors add outliers.
        rng=np.random.default_rng(90)
        xy=np.concatenate([xy,rng.uniform(35,45,(20,2))])
        distractor=rng.normal(size=(20,16));distractor/=np.linalg.norm(distractor,axis=1,keepdims=True)
        qd=np.concatenate([qd,distractor])
        corrected,audit=register(source,desc,xy,qd,noisy)
        self.assertTrue(audit['accepted'],audit)
        self.assertGreaterEqual(audit['inliers'],30)
        self.assertLess(audit['inliers'],45)
        response=encode_correction(audit['delta'],blob,sender_id='A',receiver_id='B',frame=8)
        decoded=decode_correction(response,blob,sender_id='A',receiver_id='B',frame=8)
        corrected=matrix(decoded)@noisy
        self.assertLess(np.linalg.norm(corrected[:2,3]-truth[:2,3]),.02)
        self.assertLess(abs(np.rad2deg(np.arctan2(corrected[1,0],corrected[0,0])-np.arctan2(truth[1,0],truth[0,0]))),.02)

    def test_wire_tampering_truncation_route_and_dependency_are_rejected(self):
        t,d,*_=fixture()
        blob=encode_summary(t,d,receiver_id='B',frame=1,time_ms=100,feature_id='f')
        wrong=bytearray(blob);wrong[-7]^=1
        for payload in (bytes(wrong),blob[:-1],blob+b'bad'):
            with self.assertRaises(ValueError):
                decode_summary(payload,receiver_id='B',frame=1,feature_id='f')
        for options in (dict(receiver_id='C',frame=1,feature_id='f'),dict(receiver_id='B',frame=2,feature_id='f'),dict(receiver_id='B',frame=1,feature_id='other')):
            with self.assertRaises(ValueError):
                decode_summary(blob,**options)
        correction=encode_correction([0,0,0],blob,sender_id='A',receiver_id='B',frame=1)
        with self.assertRaises(ValueError):
            decode_correction(correction,blob+b'other',sender_id='A',receiver_id='B',frame=1)

    def test_coordinate_precision_bounded_size_and_empty_summary(self):
        rng=np.random.default_rng(7)
        xy=rng.uniform(-140,140,(128,2));desc=rng.normal(size=(128,16))
        wire=encode_summary(xy,desc,receiver_id='B',frame=1,time_ms=100,feature_id='f')
        _,restored,rd=decode_summary(wire,receiver_id='B',frame=1,feature_id='f')
        self.assertLessEqual(np.max(np.abs(restored-xy)),.00500001)
        self.assertLess(len(wire),4096)
        self.assertTrue(np.allclose(np.linalg.norm(rd,axis=1),1))
        wire=encode_summary(np.empty((0,2)),np.empty((0,16)),receiver_id='B',frame=1,time_ms=100,feature_id='f')
        _,a,b=decode_summary(wire,receiver_id='B',frame=1,feature_id='f')
        self.assertEqual(a.shape,(0,2));self.assertEqual(b.shape,(0,16))

    def test_missing_overlap_keeps_initial_bitwise(self):
        t,d,s,_,n=fixture()
        result,audit=register(s,d,t+100,d,n)
        self.assertFalse(audit['accepted'])
        self.assertEqual(audit['reason'],'insufficient_matches')
        np.testing.assert_array_equal(result,n)

    def test_ambiguous_repeated_descriptor_rejects(self):
        t,d,s,_,n=fixture()
        # All points near each other make descriptors ambiguous inside the gate.
        t=t*.02;s=t.copy();d=np.ones_like(d)/4
        result,audit=register(s,d,t,d,matrix([0,0,0]))
        self.assertFalse(audit['accepted'])
        self.assertEqual(audit['matches'],0)

    def test_collinear_geometry_rejects(self):
        _,d,*_=fixture()
        t=np.stack([np.linspace(-10,10,60),np.zeros(60)],axis=1)
        n=matrix([.3,.2,0])
        result,audit=register(t,d,t,d,n)
        self.assertFalse(audit['accepted']);self.assertEqual(audit['reason'],'degenerate_geometry')
        np.testing.assert_array_equal(result,n)

    def test_identity_does_not_accept_spurious_correction(self):
        t,d,s,truth,_=fixture()
        result,audit=register(s,d,t,d,truth)
        self.assertFalse(audit['accepted']);self.assertEqual(audit['reason'],'no_fit_improvement')
        np.testing.assert_array_equal(result,truth)

    def test_correction_limit_rejects_large_estimate(self):
        t,d,s,truth,_=fixture()
        n=matrix([1.5,0,0])@truth
        result,audit=register(s,d,t,d,n)
        self.assertFalse(audit['accepted']);self.assertEqual(audit['reason'],'correction_limit')
        np.testing.assert_array_equal(result,n)

    def test_ransac_is_deterministic_and_does_not_mutate_inputs(self):
        t,d,s,_,n=fixture()
        old=[x.copy() for x in (t,d,s,n)]
        a,first=register(s,d,t,d,n,seed=303)
        b,second=register(s,d,t,d,n,seed=303)
        np.testing.assert_array_equal(a,b);self.assertEqual(first,second)
        for x,y in zip((t,d,s,n),old):np.testing.assert_array_equal(x,y)

    def test_sparse_proposal_physical_coordinates_and_empty_map(self):
        f=np.zeros((32,10,20))
        f[:16,4,7]=np.arange(1,17)
        xy,desc=propose(f,[-10,-5,-3,10,5,2])
        np.testing.assert_allclose(xy,[[-2.5,-.5]])
        self.assertEqual(desc.shape,(1,16))
        xy,desc=propose(np.zeros_like(f),[-10,-5,-3,10,5,2])
        self.assertEqual(xy.shape,(0,2));self.assertEqual(desc.shape,(0,16))

    def test_invalid_inputs_reject(self):
        t,d,s,_,n=fixture()
        s[0,0]=np.nan
        with self.assertRaises(ValueError):register(s,d,t,d,n)
        with self.assertRaises(ValueError):propose(np.zeros((2,10,10)),[-1,-1,-1,1,1,1])
        with self.assertRaises(ValueError):encode_summary(t,np.zeros((59,16)),receiver_id='B',frame=1,time_ms=0,feature_id='f')

    def test_estimator_has_no_oracle_inputs_and_preserves_height_tilt(self):
        self.assertEqual(list(inspect.signature(register).parameters),['source_xy','source_desc','target_xy','target_desc','initial','seed','settings'])
        t,d,s,_,n=fixture()
        n[2]=[.02,-.03,.999,1.2]
        corrected,audit=register(s,d,t,d,n)
        self.assertTrue(audit['accepted'])
        np.testing.assert_array_equal(corrected[2:],n[2:])

    def test_original_feature_hook_is_read_only_and_removed_on_error(self):
        import torch
        from run_geometry import extract
        class Dummy(torch.nn.Module):
            def __init__(self):
                super().__init__();self.naive_compressor_list=torch.nn.ModuleList([torch.nn.Identity()]);self.fail=False
            def forward(self,batch):
                out=self.naive_compressor_list[0](batch['local'])
                if self.fail:raise RuntimeError('downstream')
                return out
        model=Dummy().eval();x=torch.randn(2,32,10,20);old=x.clone()
        captured=extract(model,{'ego':{'local':x}})
        np.testing.assert_array_equal(captured,x.numpy())
        self.assertEqual(len(model.naive_compressor_list[0]._forward_pre_hooks),0)
        self.assertTrue(torch.equal(x,old))
        model.fail=True
        with self.assertRaises(RuntimeError):extract(model,{'ego':{'local':x}})
        self.assertEqual(len(model.naive_compressor_list[0]._forward_pre_hooks),0)

    def test_hook_observes_local_scale0_in_actual_original_forward(self):
        import ast
        import torch
        from run_geometry import extract
        path=Path(__file__).resolve().parents[3]/'CoSDH-main/opencood/models/point_pillar_comm_multiscale.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='PointPillarCommMultiscale')
        forward=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward')
        namespace=dict(torch=torch,normalize_pairwise_tfm=lambda t,*a:t)
        exec(compile(ast.Module(body=[forward],type_ignores=[]),str(path),'exec'),namespace)
        class Scatter(torch.nn.Module):
            def forward(self,batch):
                return dict(batch,spatial_features=batch['voxel_features'])
        class Backbone(torch.nn.Module):
            def forward(self,batch):return dict(batch,spatial_features_2d=batch['spatial_features'])
            def get_multiscale_feature(self,x):return [x,x*2,x*3]
            def decode_multiscale_feature(self,x):return sum(x)/3
        class Compressor(torch.nn.Module):
            def forward(self,x,use_fp16=True):return x
        class Fusion(torch.nn.Module):
            def forward(self,x,*args):return x[:1],None
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pillar_vfe=torch.nn.Identity();self.scatter=Scatter();self.backbone=Backbone()
                self.fusion_net=torch.nn.ModuleList([Fusion() for _ in range(3)])
                self.naive_compressor_list=torch.nn.ModuleList([Compressor() for _ in range(3)])
                self.cls_head=torch.nn.Conv2d(32,2,1);self.reg_head=torch.nn.Conv2d(32,14,1)
                self.req_points_threshold=-1;self.shrink_flag=False;self.compression=True;self.use_dir=False;self.voxel_size=[.4,.4,4]
            forward=namespace['forward']
        model=Model().eval()
        x=torch.randn(2,32,10,20)
        ego=dict(processed_lidar=dict(voxel_features=x,voxel_coords=torch.zeros(1,4),voxel_num_points=torch.ones(1)),
            record_len=torch.tensor([2]),pairwise_t_matrix=torch.eye(4).repeat(1,2,2,1,1))
        before={k:v.clone() for k,v in model.state_dict().items()}
        with torch.no_grad():captured=extract(model,{'ego':ego})
        np.testing.assert_array_equal(captured,x.numpy())
        for k,v in model.state_dict().items():self.assertTrue(torch.equal(before[k],v))


if __name__=='__main__':
    unittest.main(verbosity=2)
