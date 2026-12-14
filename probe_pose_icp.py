"""CPU-only real-cloud pose-registration probe. No model or AP evaluation."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import random
import sys
import numpy as np
from pose_icp import planar_icp


def own_points(content):
    """Only agent index zero in this sender's local-coordinate voxel batch."""
    lidar = content['processed_lidar']
    def array(x):
        return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)
    features = array(lidar['voxel_features'])
    coords = array(lidar['voxel_coords'])
    counts = array(lidar['voxel_num_points'])
    assert coords.ndim == 2 and coords.shape[1] == 4
    keep = coords[:, 0] == 0
    features, counts = features[keep], counts[keep]
    assert np.all((counts > 0) & (counts <= features.shape[1]))
    mask = np.arange(features.shape[1])[None] < counts[:, None]
    points = features[:, :, :3][mask].astype(np.float64)
    return points[np.isfinite(points).all(axis=1)]


def select_points(points, grid_m, maximum):
    if not len(points):
        return points.copy()
    # Deterministic representative per 3D grid cell; no label/GT filtering.
    _, first = np.unique(np.floor(points/grid_m).astype(np.int64), axis=0, return_index=True)
    selected = points[np.sort(first)]
    if len(selected) > maximum:
        index = np.random.default_rng(303).choice(len(selected), maximum, replace=False)
        selected = selected[np.sort(index)]
    return selected


def project(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def lift(delta):
    result = np.eye(4)
    result[:2, :2] = delta[:2, :2]
    result[:2, 3] = delta[:2, 2]
    return result


def metric(estimate, reference):
    translation = float(np.linalg.norm(estimate[:2, 3]-reference[:2, 3]))
    yaw = np.arctan2(estimate[1, 0], estimate[0, 0])-np.arctan2(reference[1, 0], reference[0, 0])
    return translation, float(abs(np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw)))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream-root', required=True)
    p.add_argument('--model_dir', required=True, help='Read config.yaml only; weights are not loaded')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--frames', type=int, default=10)
    p.add_argument('--position-std', type=float, required=True)
    p.add_argument('--yaw-std', type=float, required=True)
    p.add_argument('--pose-seed', type=int, default=303)
    p.add_argument('--grid-m', type=float, required=True)
    p.add_argument('--max-points', type=int, required=True)
    p.add_argument('--correspondence-m', type=float, required=True)
    p.add_argument('--min-pairs', type=int, required=True)
    p.add_argument('--min-overlap', type=float, required=True)
    p.add_argument('--max-translation-m', type=float, required=True)
    p.add_argument('--max-yaw-deg', type=float, required=True)
    opt = p.parse_args()
    assert opt.frames > 0 and np.isfinite(opt.grid_m) and opt.grid_m > 0 and opt.max_points >= opt.min_pairs
    assert np.isfinite(opt.position_std) and np.isfinite(opt.yaw_std) and min(opt.position_std,opt.yaw_std) >= 0
    out = Path(opt.output_dir).resolve()
    assert not out.exists(), 'Use a new output directory'
    root = Path(opt.upstream_root).resolve()
    sys.path.insert(0,str(root))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.data_utils.datasets import build_dataset
    from pose_dataset import PoseErrorDataset
    random.seed(303);np.random.seed(303)
    cfg = load_yaml(None,opt)
    for key in ('root_dir','validate_dir','test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(root/cfg[key])
    cfg['validate_dir']=cfg['test_dir'];cfg['fusion']['core_method']='intermediatelate'
    assert not cfg.get('noise_setting',{}).get('add_noise',False)
    base=build_dataset(cfg,visualize=False,train=False)
    assert not base.proj_first
    dataset=PoseErrorDataset(base,opt.position_std,opt.yaw_std,opt.pose_seed)
    settings=dict(correspondence_m=opt.correspondence_m,min_pairs=opt.min_pairs,
                  min_overlap=opt.min_overlap,max_translation_m=opt.max_translation_m,
                  max_yaw_deg=opt.max_yaw_deg)
    rows=[]
    out.mkdir(parents=True)
    (out/'arguments.json').write_text(json.dumps(vars(opt),indent=2),encoding='utf8')
    with (out/'agent_audit.jsonl').open('w',encoding='utf8') as audit:
        for frame in range(min(opt.frames,len(dataset))):
            batch=dataset.collate_batch_test([dataset[frame]])
            target=select_points(own_points(batch['ego']),opt.grid_m,opt.max_points)
            scene=bisect.bisect_right(base.len_record,frame)
            for agent,content in batch.items():
                if agent=='ego':continue
                assert str(content['cav_id_list'][0])==str(agent)
                source=select_points(own_points(content),opt.grid_m,opt.max_points)
                estimated=content['transformation_matrix'].detach().cpu().numpy().astype(np.float64)
                coarse=project(source,estimated)
                delta,report=planar_icp(coarse[:,:2],target[:,:2],**settings)
                corrected=lift(delta)@estimated
                # Oracle reference is accessed ONLY after registration, for scoring.
                reference=content['transformation_matrix_clean'].detach().cpu().numpy().astype(np.float64)
                before=metric(estimated,reference);after=metric(corrected,reference)
                row=dict(frame=frame,scenario_index=scene,sender=str(agent),**report,
                         xy_error_before_m=before[0],xy_error_after_m=after[0],
                         yaw_error_before_deg=before[1],yaw_error_after_deg=after[1],
                         source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                         target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                         proposed_delta_xy=delta.tolist(),
                         extra_remote_xyz_fp32_bytes_estimate=int(source.size*4))
                audit.write(json.dumps(row)+'\n');audit.flush();rows.append(row)
            print(f'Checked {frame+1}/{min(opt.frames,len(dataset))}',flush=True)
    assert rows,'No remote agents evaluated'
    summary=dict(checked_agent_frames=len(rows),accepted=sum(r['accepted'] for r in rows),
                 translation_improved=sum(r['xy_error_after_m']<r['xy_error_before_m']-1e-6 for r in rows),
                 translation_worsened=sum(r['xy_error_after_m']>r['xy_error_before_m']+1e-6 for r in rows),
                 yaw_improved=sum(r['yaw_error_after_deg']<r['yaw_error_before_deg']-1e-6 for r in rows),
                 yaw_worsened=sum(r['yaw_error_after_deg']>r['yaw_error_before_deg']+1e-6 for r in rows),
                 mean_xy_error_before_m=float(np.mean([r['xy_error_before_m'] for r in rows])),
                 mean_xy_error_after_m=float(np.mean([r['xy_error_after_m'] for r in rows])),
                 mean_yaw_error_before_deg=float(np.mean([r['yaw_error_before_deg'] for r in rows])),
                 mean_yaw_error_after_deg=float(np.mean([r['yaw_error_after_deg'] for r in rows])),
                 scope='CPU geometry only; own local voxel points; remote point coordinates require extra communication. No history, model inference or AP. Clean transforms used solely for post-registration metrics. Explicit synthetic noise and algorithm settings, not real deployment claims.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2));print('POSE_ICP_PROBE_OK',flush=True)


if __name__=='__main__':main()
