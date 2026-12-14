"""Own-voxel-only access to frozen CoSDH's existing intermediate-late path."""
from contextlib import contextmanager
import random
import numpy as np
import torch


def singleton(content,agent_index):
    vox=content['processed_lidar'];coords=vox['voxel_coords'];mask=coords[:,0]==agent_index
    selected={k:vox[k][mask].clone() for k in ('voxel_features','voxel_num_points','voxel_coords')}
    selected['voxel_coords'][:,0]=0
    return dict(processed_lidar=selected,record_len=torch.ones_like(content['record_len'][:1]),_ego_flag=False)


def fingerprint(data):
    import hashlib
    h=hashlib.sha256()
    for name in ('voxel_features','voxel_num_points','voxel_coords'):
        a=data['processed_lidar'][name].detach().cpu().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


@contextmanager
def preserve_random_state():
    states=(random.getstate(),np.random.get_state(),torch.get_rng_state())
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:yield
    finally:
        random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2])
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)


def predict(model,data,anchor_box,postprocessor):
    if model.training:raise ValueError('Local detector must remain frozen/eval')
    if not len(data['processed_lidar']['voxel_features']):return np.empty((0,8,3),dtype=np.float32),np.empty(0,dtype=np.float32),False
    with torch.no_grad():
        prediction=model(data)
        # Decode with identity transform and preprovisioned anchor boxes only.
        # No pose estimate, remote tensor, fused output or object GT is provided.
        regression=prediction['reg_preds']
        # Original delta_to_boxes3d allocates like regression, NOT like anchors.
        # Its corner rotation uses FP32 and homogeneous padding uses the default
        # floating dtype. Match that geometry promotion without casting inputs.
        geometry_dtype=torch.promote_types(torch.promote_types(regression.dtype,torch.float32),torch.get_default_dtype())
        local=dict(anchor_box=anchor_box.clone(),transformation_matrix=torch.eye(4,device=regression.device,dtype=geometry_dtype))
        boxes,scores=postprocessor.post_process({'ego':local},{'ego':prediction})
    if boxes is None:
        if scores is not None:raise ValueError('Inconsistent empty detector output')
        return np.empty((0,8,3),dtype=np.float32),np.empty(0,dtype=np.float32),True
    return boxes.detach().cpu().numpy().astype(np.float32),scores.detach().cpu().numpy().astype(np.float32),True


def postprocess_contract(postprocessor):
    p=postprocessor.params
    return dict(score_threshold=float(p['target_args']['score_threshold']),nms_thresh=float(p['nms_thresh']),
        order=str(p['order']),output_range=[float(v) for v in p['gt_range']],
        confidence_beta=None,confidence_threshold=None,detector_mode='_ego_flag=False; own voxels only',
        local_identity_dtype='promote(regression, float32 corner rotation, default homogeneous padding)',local_identity_device='regression_output.device')
