"""External adapter. Frozen CoSDH features/heads; NEW dense pair fusion path."""
import torch
from torch import nn
from wire import pack,unpack


class FrozenCoSDHPair(nn.Module):
    def __init__(self,model,codec):
        super().__init__();self.perception=model;self.codec=codec
        model.eval()
        for p in model.parameters():p.requires_grad=False

    def train(self,mode=True):
        super().train(mode);self.perception.eval();return self

    def extract(self,ego):
        from opencood.utils.transformation_utils import normalize_pairwise_tfm
        from opencood.models.sub_modules.torch_transformation_utils import warp_affine_simple
        p=self.perception
        if ego['record_len'].numel()!=1 or int(ego['record_len'][0])!=2:
            raise ValueError('Exactly one receiver and one sender required')
        with torch.no_grad():
            batch={**ego['processed_lidar'],'record_len':ego['record_len']}
            batch=p.pillar_vfe(batch);batch=p.scatter(batch)
            spatial=batch['spatial_features']
            feats=p.backbone.get_multiscale_feature(spatial)
            # Perfect relative pose is an explicit serialized shared input.
            original=ego['pairwise_t_matrix'][0,1,0]
            pose_message=pack(original.cpu().numpy().astype('<f4'),'pose')
            shared=torch.from_numpy(unpack(pose_message,'pose')).to(original)
            pair=torch.eye(4,device=shared.device,dtype=shared.dtype).expand(1,2,2,4,4).clone()
            pair[0,1,0]=shared;pair[0,0,1]=torch.linalg.inv(shared)
            affine=normalize_pairwise_tfm(pair,*spatial.shape[-2:],p.voxel_size[0])
            receivers=[];senders=[]
            for i,f in enumerate(feats):
                if f.shape[1]!=self.codec.cfg['channels'][i]:raise ValueError('Actual channel mismatch')
                # Sender-side alignment uses relative metadata only, not F_B.
                sender=warp_affine_simple(f[1:2],affine[0,0,1:2],f.shape[-2:])
                receiver=p.naive_compressor_list[i](f[0:1],use_fp16=True)
                receivers.append(receiver.detach());senders.append(sender.detach())
        return senders,receivers,shared.detach()

    def detect(self,fused):
        p=self.perception
        # Frozen parameters do NOT mean torch.no_grad here: detection loss must
        # differentiate through the original deblocks/shrink/heads to the codec.
        x=p.backbone.decode_multiscale_feature(fused)
        if p.shrink_flag:x=p.shrink_conv(x)
        out=dict(cls_preds=p.cls_head(x),reg_preds=p.reg_head(x))
        if p.use_dir:out['dir_preds']=p.dir_head(x)
        return out

    def forward(self,ego,reference=None):
        sender,receiver,pose=self.extract(ego)
        if reference=='ego':fused=receiver
        elif reference=='full':fused=[torch.maximum(a,b) for a,b in zip(sender,receiver)]
        elif reference is None:fused=self.codec(sender,receiver,pose)
        else:raise ValueError(reference)
        return self.detect(fused)
