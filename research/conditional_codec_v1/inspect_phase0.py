"""Local source/checkpoint audit; no dataset inference or environment mutation."""
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def main():
    torch.set_num_threads(1)
    weight=ROOT/'cosdh_reproduction/net_epoch26.pth'
    state=torch.load(weight,map_location='cpu',weights_only=True)
    source=ROOT/'CoSDH-main/opencood/models/sub_modules/base_bev_backbone.py'
    spec=importlib.util.spec_from_file_location('audited_backbone',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg=dict(layer_nums=[3,5,8],layer_strides=[2,2,2],num_filters=[64,128,256],
             upsample_strides=[1,2,4],num_upsample_filter=[128,128,128])
    backbone=module.BaseBEVBackbone(cfg,64).eval()
    backbone.load_state_dict({k[len('backbone.'):]:v for k,v in state.items() if k.startswith('backbone.')},strict=True)
    with torch.no_grad():
        feats=backbone.get_multiscale_feature(torch.zeros(1,64,192,704))
        dims=[list(f.shape) for f in feats]
    report=dict(phase='Phase0',environment=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
        cuda=torch.cuda.is_available(),gpu_count=torch.cuda.device_count(),
        optional_dependencies={k:bool(importlib.util.find_spec(k)) for k in ('yaml','spconv','open3d','icecream','pyquaternion')}),
        checkpoint=str(weight),checkpoint_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
        actual_frozen_backbone_output_shapes=dims,
        shape_scope='Original backbone loaded strictly with epoch26; synthetic zero scatter input, not a point-cloud/detection test.',
        original_encoder_weight_shapes={k:list(v.shape) for k,v in state.items() if 'naive_compressor_list' in k and '.encoder.0.weight' in k},
        local_dataset_present=(ROOT/'CoSDH-main/dataset/OPV2V/train').is_dir(),
        limitations=['No CUDA or local OPV2V training data. Full OpenCOOD inference unavailable in current environment.',
                     'Existing server environment evidence is historical, not a current live inspection.'])
    out=HERE/'reports';out.mkdir(exist_ok=True)
    (out/'phase0_inventory.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
