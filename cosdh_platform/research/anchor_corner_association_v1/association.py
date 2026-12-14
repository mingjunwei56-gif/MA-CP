"""Estimated-pose association and a separate offline compatible-count bound."""
import numpy as np

SETTINGS=dict(spatial_gate_m=3.,ratio=.95,diagnostic_distances_m=[.2,.4,.8],min_registration_pairs=6,parameter_search=False)


def distances(source_xy,target_xy,transform):
    s,t,m=map(lambda x:np.asarray(x,dtype=float),(source_xy,target_xy,transform))
    if s.ndim!=2 or t.ndim!=2 or s.shape[1]!=2 or t.shape[1]!=2 or m.shape!=(4,4) or any(not np.isfinite(a).all() for a in (s,t,m)):raise ValueError('Invalid finite coordinates/transform')
    return np.linalg.norm((s@m[:2,:2].T+m[:2,3])[:,None,:]-t[None,:,:],axis=2)


def associate(source_xy,target_xy,estimated_transform):
    d=distances(source_xy,target_xy,estimated_transform)
    if not d.size:return np.empty((0,2),dtype=int)
    cost=np.where(d<=SETTINGS['spatial_gate_m'],d,np.inf);j=np.argmin(cost,axis=1);i=np.argmin(cost,axis=0)
    ordered=np.sort(cost,axis=1);best=ordered[:,0];second=ordered[:,1] if cost.shape[1]>1 else np.full(cost.shape[0],np.inf)
    allowed=np.isfinite(best)&((~np.isfinite(second))|(best<SETTINGS['ratio']*second))
    ids=np.flatnonzero(allowed&(i[j]==np.arange(len(j))))
    return np.stack([ids,j[ids]],axis=1)


def maximum_compatible_pairs(allowed):
    """Maximum cardinality, NOT a minimum-cost or physically verified match."""
    graph=np.asarray(allowed,dtype=bool)
    if graph.ndim!=2:raise ValueError('Bipartite matrix required')
    matched_target=np.full(graph.shape[1],-1,dtype=int)
    def augment(source,seen):
        for target in np.flatnonzero(graph[source]):
            if seen[target]:continue
            seen[target]=True
            if matched_target[target]<0 or augment(matched_target[target],seen):
                matched_target[target]=source;return True
        return False
    for source in range(graph.shape[0]):augment(source,np.zeros(graph.shape[1],dtype=bool))
    pairs=[(int(source),target) for target,source in enumerate(matched_target) if source>=0]
    return np.array(sorted(pairs),dtype=int).reshape(-1,2)


def offline_count_bound(source_xy,target_xy,accurate_transform):
    d=distances(source_xy,target_xy,accurate_transform)
    return {str(radius):len(maximum_compatible_pairs(d<=radius)) for radius in SETTINGS['diagnostic_distances_m']}
