"""Read-only dependency and synthetic alignment check; no model/data/GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream-root',required=True)
    opt=p.parse_args()
    root=Path(opt.upstream_root).resolve()
    sys.path.insert(0,str(root))
    hashes={}
    for name in ('box_align_v2.py','pose_graph_optim.py'):
        path=root/'opencood/models/sub_modules'/name
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(dict(source_sha256=hashes),indent=2),flush=True)
    try:
        import g2o
        from opencood.models.sub_modules.box_align_v2 import box_alignment_relative_sample_np
        from opencood.utils.box_utils import boxes_to_corners_3d
    except Exception as e:
        print(json.dumps(dict(status='BACKEND_NOT_READY',error=f'{type(e).__name__}: {e}',
                              action='Report this error; no packages were installed or changed.'),indent=2))
        return 1
    # Four common objects, not a degenerate single-point scene.
    centers=np.array([[8,3],[15,-4],[25,6],[32,-7]],dtype=float)
    world_boxes=np.array([[x,y,0,3.9,1.6,1.56,.15] for x,y in centers])
    agent_boxes=world_boxes.copy();agent_boxes[:,0]-=4
    corners=[boxes_to_corners_3d(b,order='lwh') for b in (world_boxes,agent_boxes)]
    noisy=np.array([[0,0,0,0,0,0],[4.2,-.1,0,0,.3,0]],dtype=float)
    refined=box_alignment_relative_sample_np(corners,noisy.copy(),uncertainty_list=None,
                  use_uncertainty=False,thres=1.5,max_iterations=100)
    assert np.isfinite(refined).all()
    np.testing.assert_allclose(refined[0],[0,0,0],atol=1e-6)
    np.testing.assert_allclose(refined[1],[4,0,0],atol=1e-3)
    print(json.dumps(dict(status='COALIGN_BACKEND_OK',refined_xy_yaw_deg=refined.tolist(),
                          scope='Synthetic geometry only; does not validate real detections or AP.'),indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
