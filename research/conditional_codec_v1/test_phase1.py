"""CPU tests: actual original detection loss, synthetic features, no AP claim."""
import ast
from copy import deepcopy
from collections import OrderedDict
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from codec import PairCodec,ConditionalEncoder,IndependentEncoderBaseline
from wire import pack,unpack,quantized_roundtrip,CommunicationAccounting
from pairs import nearest_pair

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
torch.set_num_threads(1)


def original_loss():
    # Execute unchanged upstream loss class/helpers, omitting unavailable
    # optional OpenCOOD imports. IoU branch is disabled as in baseline config.
    source=ROOT/'CoSDH-main/opencood/loss/point_pillar_loss.py'
    tree=ast.parse(source.read_text(encoding='utf8'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
    common=ast.parse((ROOT/'CoSDH-main/opencood/utils/common_utils.py').read_text(encoding='utf8'))
    dependencies=[n for n in common.body if isinstance(n,ast.FunctionDef) and n.name in ('limit_period','check_numpy_to_torch')]
    space=dict(torch=torch,nn=nn,F=F,np=np)
    exec(compile(ast.Module(body=dependencies+nodes,type_ignores=[]),str(source),'exec'),space)
    return space['PointPillarLoss'](dict(pos_cls_weight=2,cls=dict(alpha=.25,gamma=2.,weight=1),
        reg=dict(sigma=3.,weight=2.),dir=dict(weight=.2,args=dict(num_bins=2,dir_offset=.7853,anchor_yaw=[0,90]))))


def tiny_config():
    c=json.loads((HERE/'config.json').read_text())
    c.update(channels=[8,12,16],conditional_latents=[2,2,2],independent_latents=[2,2,3],
             hidden_channels=16,summary_channels=2,summary_stride=2,total_application_budget_bytes=4096)
    return c


def features():
    torch.manual_seed(303)
    sizes=[(8,12),(4,6),(2,3)];dims=[8,12,16]
    return [torch.randn(1,c,h,w) for c,(h,w) in zip(dims,sizes)], [torch.zeros(1,c,h,w) for c,(h,w) in zip(dims,sizes)]


class Tests(unittest.TestCase):
    def test_wire_crc_length_and_real_quantization(self):
        a=np.arange(48,dtype=np.uint8).reshape(1,2,4,6);m=pack(a,'summary',1)
        np.testing.assert_array_equal(a,unpack(m,'summary',1));self.assertEqual(len(m),32+a.nbytes)
        for broken in (m[:-1],m[:-1]+bytes([m[-1]^1])):
            with self.assertRaises(ValueError):unpack(broken,'summary',1)
        x=torch.linspace(-1,1,31).reshape(1,1,1,31).requires_grad_()
        value,m=quantized_roundtrip(x,'feature',0,True)
        exact=torch.from_numpy(unpack(m,'feature')).float()/127.5-1
        torch.testing.assert_close(value,exact,rtol=0,atol=0)
        value.sum().backward();torch.testing.assert_close(x.grad,torch.ones_like(x))

    def test_sender_cannot_read_full_receiver_and_feedback_is_used(self):
        torch.manual_seed(1);ind=IndependentEncoderBaseline(8,2,16,2)
        fa=torch.randn(1,8,8,12);q1=torch.zeros(1,2,4,6);q2=torch.ones_like(q1)
        torch.testing.assert_close(ind(fa,q1),ind(fa,q2),rtol=0,atol=0)
        con=ConditionalEncoder(8,2,16,2)
        self.assertGreater(float((con(fa,q1)-con(fa,q2)).detach().abs().sum()),0)
        self.assertEqual(list(__import__('inspect').signature(PairCodec.sender_messages).parameters),
                         ['self','sender','received_summaries','ledger'])

    def test_original_detection_loss_gradients_and_frozen_head(self):
        criterion=original_loss()
        targets=dict(pos_equal_one=torch.ones(1,8,12,2),neg_equal_one=torch.zeros(1,8,12,2),
                     targets=torch.zeros(1,8,12,14))
        for mode in PairCodec.MODES:
            torch.manual_seed(303);c=PairCodec(tiny_config(),mode);sender,receiver=features()
            head=nn.ModuleDict({k:nn.Conv2d(36,n,1) for k,n in [('cls_preds',2),('reg_preds',14),('dir_preds',4)]})
            for p in head.parameters():p.requires_grad=False
            frozen=deepcopy(head.state_dict());opt=torch.optim.Adam([p for p in c.parameters() if p.requires_grad],lr=.001)
            before=deepcopy(c.state_dict());fused=c(sender,receiver,torch.eye(4))
            all_scales=torch.cat([F.interpolate(f,size=(8,12),mode='bilinear',align_corners=False) for f in fused],1)
            output={k:m(all_scales) for k,m in head.items()}
            loss=criterion(output,targets);self.assertTrue(torch.isfinite(loss));loss.backward()
            for name,group in [('encoder',c.encoders),('decoder',c.decoders)]+([('summary',c.summaries)] if mode=='conditional' else []):
                grads=[p.grad for p in group.parameters() if p.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads),name)
                self.assertGreater(sum(float(g.abs().sum()) for g in grads),0,name)
            self.assertTrue(all(p.grad is None for p in head.parameters()))
            opt.step();self.assertTrue(any(not torch.equal(v,before[k]) for k,v in c.state_dict().items()))
            self.assertTrue(all(torch.equal(v,frozen[k]) for k,v in head.state_dict().items()))

    def test_same_total_budget_and_feedback_not_free(self):
        for mode in PairCodec.MODES:
            c=PairCodec(tiny_config(),mode).eval();sender,receiver=features()
            with torch.no_grad():c(sender,receiver,torch.eye(4))
            ledger=c.last_ledger
            self.assertEqual(ledger['transmitted_application_bytes'],4096)
            self.assertEqual(ledger['message_bytes']+ledger['application_padding_bytes'],4096)
            self.assertEqual('summary' in ledger['by_kind'],mode=='conditional')
        with self.assertRaises(ValueError):
            account=CommunicationAccounting(1);account.add('pose',b'12');account.finish()

    def test_pair_choice_does_not_use_gt(self):
        raw=OrderedDict((i,dict(ego=i==1,params={'lidar_pose':[x,0,0,0,0,0]})) for i,x in [(1,0),(3,2),(2,2)])
        self.assertEqual(list(nearest_pair(raw,70)),[1,2])
        self.assertIsNone(nearest_pair(raw,1))

    def test_full_resolution_fixed_cost(self):
        shapes=[(96,352),(48,176),(24,88)]
        counts={}
        for mode,channels in [('independent',[4,8,21]),('conditional',[4,8,16])]:
            a=CommunicationAccounting(250000)
            a.add('pose',pack(np.eye(4,dtype=np.float32),'pose'))
            for i,(c,(h,w)) in enumerate(zip(channels,shapes)):
                a.add('feature',pack(np.zeros((1,c,h,w),dtype=np.uint8),'feature',i))
                if mode=='conditional':a.add('summary',pack(np.zeros((1,4,(h+3)//4,(w+3)//4),dtype=np.uint8),'summary',i))
            counts[mode]=a.finish()
        self.assertEqual(counts['independent']['message_bytes'],247296)
        self.assertEqual(counts['conditional']['message_bytes'],247920)
        self.assertEqual(counts['conditional']['by_kind']['summary'],11184)


if __name__=='__main__':unittest.main(verbosity=2)
