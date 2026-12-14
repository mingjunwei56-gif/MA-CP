"""Report-pose uncertainty -> backward demand sampling, no feature transformation."""
import numpy as np
import torch
import torch.nn.functional as F
AXES=('x','y','z','roll','yaw','pitch')

def pose_error(seed,index,std):
    if set(std)!=set(AXES) or any(not np.isfinite(v) or v<0 for v in std.values()):raise ValueError('Invalid six-axis uncertainty')
    rng=np.random.default_rng(np.random.SeedSequence([seed,index,17]))
    return rng.normal(0,1,size=6)*np.array([std[k] for k in AXES])

def geometry(current,source,error,x_to_world):
    current=np.asarray(current,dtype=float);source=np.asarray(source,dtype=float);error=np.asarray(error,dtype=float)
    if current.shape!=(6,) or source.shape!=(6,) or error.shape!=(6,) or not np.isfinite(np.r_[current,source,error]).all():raise ValueError('Finite6D poses required')
    reported=source+error
    matrix=np.linalg.solve(x_to_world(reported),x_to_world(current))
    return matrix,reported

def sample_demand(source,matrix,voxel_size,normalize):
    if source.ndim!=4 or source.shape[:2]!=(1,1) or not torch.all((source==0)|(source==1)):raise ValueError('Binary receiver map [1,1,H,W] required')
    h,w=source.shape[-2:];pair=torch.as_tensor(np.array(matrix,copy=True),device=source.device,dtype=source.dtype)[None,None,None]
    affine=normalize(pair,h,w,voxel_size)[0,0,0].unsqueeze(0)
    grid=F.affine_grid(affine,source.shape,align_corners=False)
    output=F.grid_sample(source,grid,mode='nearest',padding_mode='zeros',align_corners=False)
    valid=F.grid_sample(torch.ones_like(source),grid,mode='nearest',padding_mode='zeros',align_corners=False)
    return output,dict(valid_cells=int(valid.sum().item()),cells=valid.numel(),outside_cells=int((valid==0).sum().item()),affine=affine.detach().cpu().tolist())

def compare_masks(first,second):
    if first.shape!=second.shape:raise AssertionError('Mask shape mismatch')
    a=first[1:]>0;b=second[1:]>0
    return dict(cells=a.numel(),selected=int(b.sum()),baseline_selected=int(a.sum()),flipped=int((a!=b).sum()),
        missed=int((a&~b).sum()),extra=int((~a&b).sum()),intersection=int((a&b).sum()),union=int((a|b).sum()))
