"""Deployment-observable spatial holdout features; not calibrated confidence."""
from pathlib import Path
import sys
import numpy as np

PILOT=Path(__file__).resolve().parent.parent/'anchor_summary_v1'
sys.path.insert(0,str(PILOT))
from registration import fit,matrix,project,SETTINGS


def spatial_blocks(source_xy):
    xy=np.asarray(source_xy,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all():raise ValueError('Finite local XY required')
    if not len(xy):return np.empty(0,dtype=np.int64)
    median=np.median(xy,axis=0)
    return (xy[:,0]>=median[0]).astype(np.int64)+2*(xy[:,1]>=median[1]).astype(np.int64)


def huber_sum(residual,scale=SETTINGS['inlier_m']):
    length=np.linalg.norm(residual,axis=1)
    return float(np.where(length<=scale,.5*length**2,scale*(length-.5*scale)).sum())


def train_candidate(source_in_receiver,target,seed):
    """Original two-point consensus/refit rules on training pairs ONLY.

    A structurally valid proposal is exposed even if its training improvement
    fails the original .02m acceptance gate; this is feature measurement, never
    an online correction decision. Excessive/degenerate fits are not scored.
    """
    a=np.array(source_in_receiver,dtype=float,copy=True);b=np.array(target,dtype=float,copy=True)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Paired finite XY required')
    record=dict(available=False,train_passed_original_gate=False,reason='insufficient_matches',inliers=0)
    if len(a)<SETTINGS['min_pairs']:return record
    rng=np.random.default_rng(seed);best=np.zeros(len(a),dtype=bool);best_rmse=float('inf')
    for _ in range(SETTINGS['ransac_trials']):
        pair=rng.choice(len(a),2,replace=False)
        if np.linalg.norm(a[pair[0]]-a[pair[1]])<1. or np.linalg.norm(b[pair[0]]-b[pair[1]])<1.:continue
        delta=fit(a[pair],b[pair]);residual=np.linalg.norm(project(a,matrix(delta))-b,axis=1)
        mask=residual<=SETTINGS['inlier_m'];rmse=float(np.sqrt(np.mean(residual[mask]**2))) if mask.any() else float('inf')
        if mask.sum()>best.sum() or (mask.sum()==best.sum() and rmse<best_rmse):best,best_rmse=mask,rmse
    if best.sum()<SETTINGS['min_pairs']:record['reason']='insufficient_inliers';return record
    for _ in range(3):
        delta=fit(a[best],b[best]);final=np.linalg.norm(project(a,matrix(delta))-b,axis=1)<=SETTINGS['inlier_m']
        if np.array_equal(final,best):break
        best=final
        if best.sum()<SETTINGS['min_pairs']:record['reason']='insufficient_refit_inliers';return record
    delta=fit(a[best],b[best])
    before=float(np.sqrt(np.mean(np.sum((a[best]-b[best])**2,axis=1))))
    after=float(np.sqrt(np.mean(np.sum((project(a[best],matrix(delta))-b[best])**2,axis=1))))
    spread=min(float(np.linalg.eigvalsh(np.cov(x[best].T,bias=True))[0]) for x in (a,b))
    record.update(inliers=int(best.sum()),delta=delta.tolist(),rmse_before_m=before,rmse_after_m=after)
    if spread<SETTINGS['min_spread_eigenvalue_m2']:record['reason']='degenerate_geometry'
    elif np.linalg.norm(delta[:2])>SETTINGS['max_delta_translation_m'] or abs(np.degrees(delta[2]))>SETTINGS['max_delta_yaw_deg']:record['reason']='correction_limit'
    else:
        record['available']=True
        record['train_passed_original_gate']=bool(after<=SETTINGS['inlier_m'] and before-after>=SETTINGS['min_rmse_improvement_m'])
        record['reason']='accepted' if record['train_passed_original_gate'] else 'no_fit_improvement'
    return record


def probe(source_xy,target_xy,initial,seed=303):
    source=np.array(source_xy,dtype=float,copy=True);target=np.array(target_xy,dtype=float,copy=True);initial=np.array(initial,dtype=float,copy=True)
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=2 or initial.shape!=(4,4) or not all(np.isfinite(x).all() for x in (source,target,initial)):
        raise ValueError('Only finite paired source/target XY and estimated transform accepted')
    blocks=spatial_blocks(source);predicted=project(source,initial)
    folds=[];origins=[];angles=[];total_before=total_after=0.;held_count=0
    for block in range(4):
        train=np.flatnonzero(blocks!=block);held=np.flatnonzero(blocks==block)
        item=dict(block=block,train_indices=train.tolist(),held_indices=held.tolist(),available=False)
        if len(held)<2 or len(train)<SETTINGS['min_pairs']:
            item['reason']='insufficient_spatial_support';folds.append(item);continue
        candidate=train_candidate(predicted[train],target[train],seed+block)
        item.update(training=candidate,reason=candidate['reason'])
        if candidate['available']:
            delta=np.array(candidate['delta']);transform=matrix(delta)@initial
            before=huber_sum(target[held]-predicted[held]);after=huber_sum(target[held]-project(source[held],transform))
            item.update(available=True,heldout_loss_before=before,heldout_loss_after=after,
                heldout_relative_gain=(before-after)/max(before,1e-12))
            total_before+=before;total_after+=after;held_count+=len(held)
            origins.append(transform[:2,3]-initial[:2,3]);angles.append(float(np.degrees(delta[2])))
        folds.append(item)
    valid=[x for x in folds if x['available']]
    return dict(available_folds=len(valid),heldout_pairs_scored=held_count,total_pairs=len(source),
        heldout_pair_fraction=held_count/len(source) if len(source) else 0.,
        weighted_heldout_relative_gain=(total_before-total_after)/max(total_before,1e-12) if valid else None,
        positive_heldout_fold_fraction=sum(x['heldout_relative_gain']>0 for x in valid)/len(valid) if valid else None,
        source_origin_update_std_m=float(np.sqrt(np.var(np.array(origins),axis=0).sum())) if len(origins)>1 else None,
        yaw_update_std_deg=float(np.std(angles)) if len(angles)>1 else None,folds=folds,
        scope='Spatial holdout within the same message and precomputed mutual matches; not independent test scenes or confidence calibration. Shared systematic bias can pass this check.')
