"""Non-learned two-vertical-plane intersection reference; local observations only."""
import numpy as np

SETTINGS=dict(local_radius_m=1.6,max_center_offset_m=.8,line_distance_m=.1,min_plane_points=6,
    min_height_span_m=.4,min_tangent_span_m=.4,min_sample_separation_m=.4,ransac_trials=128,
    min_abs_normal_determinant=.5,endpoint_extrapolation_m=.4,dedup_distance_m=.4,master_seed=303,
    representation='two-vertical-plane-intersection-v1',parameter_search=False)


def fit_line(points,seed):
    if len(points)<SETTINGS['min_plane_points']:return None
    xy=points[:,:2];rng=np.random.default_rng(seed);best=None;best_key=None
    for _ in range(SETTINGS['ransac_trials']):
        i,j=rng.choice(len(xy),2,replace=False);direction=xy[j]-xy[i];length=np.linalg.norm(direction)
        if length<SETTINGS['min_sample_separation_m']:continue
        normal=np.array([-direction[1],direction[0]])/length;offset=float(xy[i]@normal)
        residual=np.abs(xy@normal-offset);mask=residual<=SETTINGS['line_distance_m'];count=int(mask.sum())
        if count<SETTINGS['min_plane_points'] or np.ptp(points[mask,2])<SETTINGS['min_height_span_m']:continue
        key=(-count,float(np.mean(residual[mask]**2)))
        if best_key is None or key<best_key:best_key=key;best=mask
    if best is None:return None
    for _ in range(3):
        center=xy[best].mean(axis=0);_,vectors=np.linalg.eigh((xy[best]-center).T@(xy[best]-center));normal=vectors[:,0]
        offset=float(center@normal);updated=np.abs(xy@normal-offset)<=SETTINGS['line_distance_m']
        if int(updated.sum())<SETTINGS['min_plane_points']:return None
        if np.array_equal(best,updated):break
        best=updated
    center=xy[best].mean(axis=0);_,vectors=np.linalg.eigh((xy[best]-center).T@(xy[best]-center));normal=vectors[:,0];offset=float(center@normal)
    tangent=np.array([-normal[1],normal[0]]);along=xy[best]@tangent
    extent=np.quantile(along,[.1,.9]);zspan=float(np.quantile(points[best,2],.9)-np.quantile(points[best,2],.1))
    if zspan<SETTINGS['min_height_span_m'] or np.diff(extent)[0]<SETTINGS['min_tangent_span_m']:return None
    return dict(normal=normal,offset=offset,mask=best,tangent=tangent,extent=extent,z_span_m=zspan,
        rmse_m=float(np.sqrt(np.mean((xy[best]@normal-offset)**2))),points=int(best.sum()))


def estimate(points,center,seed=303):
    points=np.asarray(points,dtype=float);center=np.asarray(center,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or center.shape!=(2,) or not np.isfinite(points).all() or not np.isfinite(center).all():raise ValueError('Finite local geometry required')
    local=points[np.linalg.norm(points[:,:2]-center,axis=1)<=SETTINGS['local_radius_m']]
    local=local[np.lexsort((local[:,2],local[:,1],local[:,0]))]
    output=dict(valid=False,reason='insufficient_local_geometry',xy=None,local_points=len(local))
    if len(local)<2*SETTINGS['min_plane_points'] or np.ptp(local[:,2])<SETTINGS['min_height_span_m']:return output
    first=fit_line(local,seed)
    if first is None:output['reason']='no_first_vertical_plane';return output
    second=fit_line(local[~first['mask']],seed+1)
    if second is None:output['reason']='no_second_vertical_plane';return output
    a=np.stack([first['normal'],second['normal']]);det=float(abs(np.linalg.det(a)))
    condition=float(np.linalg.cond(a))
    output.update(normal_determinant=det,condition_number=condition if np.isfinite(condition) else None)
    if det<SETTINGS['min_abs_normal_determinant']:output['reason']='near_parallel_planes';return output
    xy=np.linalg.solve(a,np.array([first['offset'],second['offset']]))
    offset=float(np.linalg.norm(xy-center));output['center_offset_m']=offset
    if offset>SETTINGS['max_center_offset_m']:output['reason']='intersection_outside_center_bound';return output
    for plane in (first,second):
        value=float(xy@plane['tangent']);lo,hi=plane['extent'];margin=SETTINGS['endpoint_extrapolation_m']
        if value<lo-margin or value>hi+margin:output['reason']='intersection_extrapolates_observed_extent';return output
    output.update(valid=True,reason='candidate',xy=xy.tolist(),plane_points=[first['points'],second['points']],
        plane_rmse_m=[first['rmse_m'],second['rmse_m']],plane_height_spans_m=[first['z_span_m'],second['z_span_m']])
    return output


def deduplicate(candidates):
    keep=np.zeros(len(candidates),dtype=bool);chosen=[]
    order=sorted([i for i,c in enumerate(candidates) if c['valid']],key=lambda i:(candidates[i]['condition_number'],sum(candidates[i]['plane_rmse_m']),i))
    for i in order:
        xy=np.asarray(candidates[i]['xy'])
        if any(np.linalg.norm(xy-p)<SETTINGS['dedup_distance_m'] for p in chosen):continue
        chosen.append(xy);keep[i]=True
    return keep
