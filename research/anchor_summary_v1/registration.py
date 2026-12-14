"""Descriptor+initial-pose gated mutual matches and reproducible SE2 RANSAC.

Only decoded receiver anchors, sender-local anchors and estimated transform
enter this module. No clean transform, labels, GT IDs, velocity or future data.
"""
import numpy as np

SETTINGS = dict(spatial_gate_m=3., descriptor_gate=.8, ratio=.95,
    inlier_m=.75, min_pairs=6, min_spread_eigenvalue_m2=1.,
    max_delta_translation_m=1., max_delta_yaw_deg=2.,
    min_rmse_improvement_m=.02, ransac_trials=256)


def matrix(delta):
    x,y,a = np.asarray(delta,dtype=float)
    c,s = np.cos(a),np.sin(a)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1]],dtype=float)


def project(xy, transform):
    return np.asarray(xy) @ transform[:2,:2].T+transform[:2,3]


def fit(source, target):
    a,b = source-source.mean(0),target-target.mean(0)
    u,_,vt = np.linalg.svd(a.T@b)
    r=vt.T@u.T
    if np.linalg.det(r)<0:
        vt[-1]*=-1
        r=vt.T@u.T
    t=target.mean(0)-source.mean(0)@r.T
    return np.array([t[0],t[1],np.arctan2(r[1,0],r[0,0])])


def mutual_matches(source_xy, source_desc, target_xy, target_desc, initial, cfg):
    if min(len(source_xy),len(target_xy)) < 2:
        return np.empty((0,2),dtype=int)
    predicted=project(source_xy,initial)
    spatial=np.linalg.norm(predicted[:,None,:]-target_xy[None,:,:],axis=2)
    descriptor=np.linalg.norm(source_desc[:,None,:]-target_desc[None,:,:],axis=2)
    cost=np.where((spatial<=cfg['spatial_gate_m'])&(descriptor<=cfg['descriptor_gate']),descriptor,np.inf)
    j=np.argmin(cost,axis=1)
    i=np.argmin(cost,axis=0)
    ordered=np.sort(cost,axis=1)
    best,second=ordered[:,0],ordered[:,1]
    # A lone spatial candidate needs no ratio decision; ambiguous ties reject.
    discriminative=np.isfinite(best)&((~np.isfinite(second))|(best<cfg['ratio']*second))
    ids=np.flatnonzero(discriminative&(i[j]==np.arange(len(j))))
    return np.stack([ids,j[ids]],axis=1)


def register(source_xy, source_desc, target_xy, target_desc, initial, *, seed=303, settings=None):
    cfg = dict(SETTINGS if settings is None else settings)
    sx,sd,tx,td = [np.array(x,dtype=float,copy=True) for x in (source_xy,source_desc,target_xy,target_desc)]
    initial=np.array(initial,dtype=float,copy=True)
    if initial.shape!=(4,4) or not np.isfinite(initial).all() or not np.allclose(initial[3],[0,0,0,1]):
        raise ValueError('Invalid estimated transform')
    if sx.ndim!=2 or tx.ndim!=2 or sx.shape[1]!=2 or tx.shape[1]!=2 or sd.ndim!=2 or td.ndim!=2 or sd.shape!=(len(sx),16) or td.shape!=(len(tx),16) or not all(np.isfinite(x).all() for x in (sx,sd,tx,td)):
        raise ValueError('Invalid local/decoded anchors')
    audit=dict(accepted=False, reason='insufficient_matches', matches=0, inliers=0,
        delta=[0.,0.,0.], rmse_before_m=None, rmse_after_m=None,
        reliability_scope='Uncalibrated fit diagnostics, not a success probability')
    matches=mutual_matches(sx,sd,tx,td,initial,cfg)
    audit['matches']=len(matches)
    if len(matches)<cfg['min_pairs']:
        return initial,audit
    a,b=project(sx[matches[:,0]],initial),tx[matches[:,1]]
    rng=np.random.default_rng(seed)
    best=np.zeros(len(a),dtype=bool)
    best_rmse=float('inf')
    for _ in range(cfg['ransac_trials']):
        pair=rng.choice(len(a),size=2,replace=False)
        if np.linalg.norm(a[pair[0]]-a[pair[1]])<1. or np.linalg.norm(b[pair[0]]-b[pair[1]])<1.:
            continue
        delta=fit(a[pair],b[pair])
        residual=np.linalg.norm(project(a,matrix(delta))-b,axis=1)
        mask=residual<=cfg['inlier_m']
        rmse=float(np.sqrt(np.mean(residual[mask]**2))) if mask.any() else float('inf')
        if mask.sum()>best.sum() or (mask.sum()==best.sum() and rmse<best_rmse):
            best,best_rmse=mask,rmse
    if best.sum()<cfg['min_pairs']:
        audit['reason']='insufficient_inliers'
        return initial,audit
    # Refit and verify the final consensus rather than reporting stale RANSAC residuals.
    for _ in range(3):
        delta=fit(a[best],b[best])
        final=np.linalg.norm(project(a,matrix(delta))-b,axis=1)<=cfg['inlier_m']
        if np.array_equal(final,best):
            break
        best=final
        if best.sum()<cfg['min_pairs']:
            audit['reason']='insufficient_refit_inliers'
            return initial,audit
    delta=fit(a[best],b[best])
    before=float(np.sqrt(np.mean(np.sum((a[best]-b[best])**2,axis=1))))
    after=float(np.sqrt(np.mean(np.sum((project(a[best],matrix(delta))-b[best])**2,axis=1))))
    spread=min(float(np.linalg.eigvalsh(np.cov(x[best].T,bias=True))[0]) for x in (a,b))
    audit.update(inliers=int(best.sum()), rmse_before_m=before,rmse_after_m=after,
        spread_eigenvalue_m2=spread, proposed_delta=delta.tolist())
    if spread<cfg['min_spread_eigenvalue_m2']:
        audit['reason']='degenerate_geometry'
    elif np.linalg.norm(delta[:2])>cfg['max_delta_translation_m'] or abs(np.rad2deg(delta[2]))>cfg['max_delta_yaw_deg']:
        audit['reason']='correction_limit'
    elif after>cfg['inlier_m'] or before-after<cfg['min_rmse_improvement_m']:
        audit['reason']='no_fit_improvement'
    else:
        audit.update(accepted=True,reason='accepted',delta=delta.tolist())
        return matrix(delta)@initial,audit
    return initial,audit
