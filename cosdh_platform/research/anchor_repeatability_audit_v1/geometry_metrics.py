"""Offline geometric-overlap proxies. No registration or decision rule."""
import numpy as np

RADII_M = (.8, 1.6, 3.2)
DISTANCES_M = (.2, .4, .8)


def transform_xyz(points, transform):
    p = np.asarray(points, dtype=float); t = np.asarray(transform, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or t.shape != (4, 4) or not np.isfinite(p).all() or not np.isfinite(t).all(): raise ValueError('Invalid finite XYZ/transform')
    return p @ t[:3,:3].T + t[:3,3]


def neighborhood(patch, supported_index, radius):
    base = int(patch['supported_indices'][supported_index]); a,b = patch['patch_indptr'][base:base+2]
    points = patch['xyz'][patch['patch_indices'][a:b]].astype(float)
    return points[np.linalg.norm(points[:,:2]-patch['anchor_xy'][base],axis=1) <= radius]


def nearest_distances(a, b, block=128):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=3 or b.shape[1]!=3 or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Invalid point arrays')
    if not len(a) or not len(b): return None,None
    da=np.empty(len(a));db=np.full(len(b),np.inf)
    for start in range(0,len(a),block):
        d=np.sum((a[start:start+block,None,:]-b[None,:,:])**2,axis=2)
        da[start:start+block]=d.min(axis=1);db=np.minimum(db,d.min(axis=0))
    return np.sqrt(da),np.sqrt(db)


def local_pca(points):
    points=np.asarray(points,dtype=float)
    if len(points)<6:return dict(available=False,points=len(points))
    centered=points-points.mean(axis=0);cov=centered.T@centered/len(points)
    values,vectors=np.linalg.eigh(cov);values=np.maximum(values,0.)
    if values.sum()<=1e-12 or values[1]<=1e-12:return dict(available=False,points=len(points))
    normal=vectors[:,0]
    return dict(available=True,points=len(points),eigenvalues_m2=values.tolist(),
        smallest_eigenvalue_fraction=float(values[0]/values.sum()),smallest_to_middle_eigenvalue_ratio=float(values[0]/values[1]),
        abs_normal_z=float(abs(normal[2])),horizontal_normal_energy=float(np.sum(normal[:2]**2)))


def overlap(a,b):
    da,db=nearest_distances(a,b)
    result=dict(available=da is not None,source_points=len(a),receiver_points=len(b),source_pca=local_pca(a),receiver_pca=local_pca(b))
    if da is None:return result
    for name,values in (('source_to_receiver',da),('receiver_to_source',db)):
        result[name]=dict(mean_m=float(values.mean()),p50_m=float(np.median(values)),p90_m=float(np.quantile(values,.9)),
            coverage={str(t):float(np.mean(values<=t)) for t in DISTANCES_M})
    result['symmetric_coverage']={str(t):.5*(result['source_to_receiver']['coverage'][str(t)]+result['receiver_to_source']['coverage'][str(t)]) for t in DISTANCES_M}
    return result
