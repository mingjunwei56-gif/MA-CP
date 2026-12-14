"""Real frozen epoch26 decode/head/loss, synthetic reduced-size BEV inputs."""
import importlib.util
import json
from pathlib import Path
import torch
from torch import nn
from codec import PairCodec
from bridge import FrozenCoSDHPair
from run import gradient_report,sha
from test_phase1 import original_loss

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def load_module(name,file):
    spec=importlib.util.spec_from_file_location(name,file);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def main():
    torch.set_num_threads(1)
    weight=ROOT/'cosdh_reproduction/net_epoch26.pth'
    state=torch.load(weight,map_location='cpu',weights_only=True)
    cfg=json.loads((HERE/'config.json').read_text())
    backbone=load_module('phase1_real_backbone',ROOT/'CoSDH-main/opencood/models/sub_modules/base_bev_backbone.py')
    down=load_module('phase1_real_shrink',ROOT/'CoSDH-main/opencood/models/sub_modules/downsample_conv.py')
    model=nn.Module();model.backbone=backbone.BaseBEVBackbone(dict(layer_nums=[3,5,8],layer_strides=[2,2,2],
        num_filters=[64,128,256],upsample_strides=[1,2,4],num_upsample_filter=[128,128,128]),64)
    model.shrink_flag=True;model.shrink_conv=down.DownsampleConv(dict(input_dim=384,kernal_size=[3],dim=[256],stride=[1],padding=[1]))
    model.cls_head=nn.Conv2d(256,2,1);model.reg_head=nn.Conv2d(256,14,1);model.dir_head=nn.Conv2d(256,4,1);model.use_dir=True
    subset={k:v for k,v in state.items() if any(k.startswith(s+'.') for s in ('backbone','shrink_conv','cls_head','reg_head','dir_head'))}
    model.load_state_dict(subset,strict=True)
    criterion=original_loss();report={}
    for mode in PairCodec.MODES:
        torch.manual_seed(303);codec=PairCodec(cfg,mode);wrapper=FrozenCoSDHPair(model,codec)
        shapes=[(64,8,24),(128,4,12),(256,2,6)]
        sender=[torch.randn(1,c,h,w) for c,h,w in shapes]
        receiver=[torch.rand(1,c,h,w)*.05 for c,h,w in shapes]
        targets=dict(pos_equal_one=torch.ones(1,8,24,2),neg_equal_one=torch.zeros(1,8,24,2),targets=torch.zeros(1,8,24,14))
        original={k:v.clone() for k,v in model.state_dict().items()}
        optimizer=torch.optim.Adam([p for p in codec.parameters() if p.requires_grad],lr=cfg['learning_rate'])
        before={k:v.clone() for k,v in codec.state_dict().items()}
        pred=wrapper.detect(codec(sender,receiver,torch.eye(4)))
        loss=criterion(pred,targets);loss.backward();grad=gradient_report(codec);optimizer.step()
        assert all(p.grad is None for p in model.parameters())
        assert all(torch.equal(v,original[k]) for k,v in model.state_dict().items())
        assert any(not torch.equal(v,before[k]) for k,v in codec.state_dict().items())
        report[mode]=dict(synthetic_detection_loss=float(loss.detach()),gradient_check=grad,ledger=codec.last_ledger,
                          frozen_original_decode_and_heads_unchanged=True)
    output=dict(status='REAL_FROZEN_HEAD_SYNTHETIC_INPUT_GRADIENT_OK',checkpoint_sha256=sha(weight),results=report,
        scope='Real original deblocks/shrink/classification-regression-direction heads and loss, reduced synthetic BEV and labels. No point-cloud data, no AP, no performance comparison conclusion.')
    dest=HERE/'reports/local_gradient_probe.json';dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(output,indent=2))
    print(output['status'])
    for name,r in report.items():print(name,r['gradient_check'])


if __name__=='__main__':main()
