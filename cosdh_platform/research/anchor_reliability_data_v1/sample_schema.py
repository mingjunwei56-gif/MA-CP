"""Strict observable-feature/GT-label separation for a GEOMETRY pilot."""
import math
from pathlib import Path
import sys
import numpy as np

RESEARCH=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(RESEARCH/'anchor_summary_v1'))
from registration import mutual_matches,matrix,project,SETTINGS
from observable_spatial_probe import probe


def observable_features(source_xy,source_desc,target_xy,target_desc,initial,audit,bounds,seed):
    matches=mutual_matches(source_xy,source_desc,target_xy,target_desc,initial,SETTINGS)
    if len(matches)!=audit['matches']:raise AssertionError('Observable match count differs')
    candidate=audit.get('proposed_delta')
    eligible=audit['reason'] in ('accepted','no_fit_improvement') and candidate is not None
    transformed=project(source_xy,initial);bounds=np.asarray(bounds)
    inside=((transformed>=bounds[:2])&(transformed<=bounds[3:5])).all(axis=1)
    d=np.linalg.norm(source_desc[matches[:,0]]-target_desc[matches[:,1]],axis=1) if len(matches) else np.empty(0)
    values=dict(source_anchor_count=len(source_xy),receiver_anchor_count=len(target_xy),matches=len(matches),
        inliers=audit['inliers'],inlier_fraction=audit['inliers']/len(matches) if len(matches) else None,
        original_gate_accepted=int(audit['accepted']),candidate_eligible=int(eligible),
        rmse_before_m=audit.get('rmse_before_m'),rmse_after_m=audit.get('rmse_after_m'),
        rmse_improvement_m=audit['rmse_before_m']-audit['rmse_after_m'] if audit.get('rmse_before_m') is not None else None,
        spread_eigenvalue_m2=audit.get('spread_eigenvalue_m2'),
        descriptor_l2_median=float(np.median(d)) if len(d) else None,
        estimated_source_inside_receiver_fraction=float(inside.mean()) if len(inside) else None,
        proposed_origin_update_m=float(np.linalg.norm((matrix(candidate)@initial)[:2,3]-initial[:2,3])) if candidate is not None else None,
        proposed_yaw_abs_deg=abs(float(np.degrees(candidate[2]))) if candidate is not None else None)
    spatial=probe(source_xy[matches[:,0]],target_xy[matches[:,1]],initial,seed=seed)
    for key in ('available_folds','heldout_pair_fraction','weighted_heldout_relative_gain','positive_heldout_fold_fraction','source_origin_update_std_m','yaw_update_std_deg'):
        values['spatial_'+key]=spatial[key]
    if any(v is not None and (type(v) not in (int,float) or not math.isfinite(v)) for v in values.values()):raise ValueError('Observable fields must be finite numeric/null')
    return values,matches,spatial


def pose_error(estimate,truth):
    angle=lambda t:np.arctan2(t[1,0],t[0,0])
    yaw=(angle(estimate)-angle(truth)+np.pi)%(2*np.pi)-np.pi
    return dict(xy_m=float(np.linalg.norm(estimate[:2,3]-truth[:2,3])),yaw_deg=float(abs(np.degrees(yaw))))


def outcome(before,after):
    xy=before['xy_m']-after['xy_m'];yaw=before['yaw_deg']-after['yaw_deg'];eps=1e-9
    if abs(xy)<=eps and abs(yaw)<=eps:label='neutral'
    elif xy>=-eps and yaw>=-eps:label='joint_improvement'
    elif xy<=eps and yaw<=eps:label='joint_harm'
    else:label='mixed'
    return dict(xy_gain_m=xy,yaw_gain_deg=yaw,dominance=label)


def offline_labels(initial,applied,candidate,truth):
    before=pose_error(initial,truth);applied_error=pose_error(applied,truth)
    return dict(before=before,original_applied_error=applied_error,original_applied_outcome=outcome(before,applied_error),
        candidate_error=pose_error(candidate,truth) if candidate is not None else None,
        candidate_outcome=outcome(before,pose_error(candidate,truth)) if candidate is not None else None,
        scope='Offline geometric outcome, NOT detection-task utility or AP. No forced scalar weighting of XY versus yaw.')
