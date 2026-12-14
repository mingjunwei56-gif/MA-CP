"""Position-grounding ablation; same semantic descriptors, observed local XYZ.

Not a learned/repeatable landmark detector. Highest retained point is an
engineering hypothesis, subject to view/occlusion/dynamics and voxel truncation.
"""
import numpy as np

SETTINGS=dict(max_snap_distance_m=.8,min_points_per_voxel=2,min_representative_z_m=-1.,max_anchors=128)


def representatives(features,counts,coords,agent,voxel_size,bounds):
    f=np.asarray(features);n=np.asarray(counts);c=np.asarray(coords)
    voxel=np.asarray(voxel_size,dtype=float);bounds=np.asarray(bounds,dtype=float)
    if f.ndim!=3 or f.shape[2]<3 or n.shape!=(len(f),) or c.shape!=(len(f),4):
        raise ValueError('Expected original local M,P,C / M / M,4 voxel arrays')
    if n.dtype.kind not in 'iu' or c.dtype.kind not in 'iu' or np.any((n<0)|(n>f.shape[1])):
        raise ValueError('Invalid counts/coordinates')
    if voxel.shape!=(3,) or np.any(voxel<=0) or bounds.shape!=(6,):raise ValueError('Invalid grid')
    indices=np.flatnonzero((c[:,0]==agent)&(n>=SETTINGS['min_points_per_voxel']))
    points=[];ids=[];slots=[]
    for row in indices:
        valid=np.asarray(f[row,:n[row],:3],dtype=float)
        if not np.isfinite(valid).all():raise ValueError('Non-finite retained point')
        # Validate observed XYZ against original z,y,x voxel coordinates. Do not
        # infer coordinates from zero padding or use the pillar VFE output.
        lower=bounds[:3]+c[row,[3,2,1]]*voxel
        if np.any(valid<lower-1e-3) or np.any(valid>lower+voxel+1e-3):
            raise ValueError('Stored point outside its voxel; local XYZ convention mismatch')
        top=int(np.argmax(valid[:,2]))
        if valid[top,2]<SETTINGS['min_representative_z_m']:continue
        points.append(valid[top]);ids.append(int(row));slots.append(top)
    return (np.asarray(points,dtype=float).reshape(-1,3),np.asarray(ids,dtype=np.int64),np.asarray(slots,dtype=np.int64))


def ground(base_xy,base_desc,points,voxel_ids,point_slots):
    xy=np.asarray(base_xy,dtype=float);desc=np.asarray(base_desc,dtype=float);points=np.asarray(points,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or desc.shape!=(len(xy),16) or points.ndim!=2 or points.shape[1]!=3:
        raise ValueError('Invalid anchors/geometry')
    if len(voxel_ids)!=len(points) or len(point_slots)!=len(points):raise ValueError('Point provenance differs')
    if not all(np.isfinite(a).all() for a in (xy,desc,points)):raise ValueError('Non-finite input')
    keep=[];selected=[];used=set();distances=[]
    for i,anchor in enumerate(xy):
        distance=np.linalg.norm(points[:,:2]-anchor,axis=1)
        # Stable physical-coordinate tie breaking avoids depending on the
        # spconv voxel enumeration when candidates have equal distances.
        order=np.lexsort((points[:,2],points[:,1],points[:,0],distance))
        for j in order:
            if distance[j]>SETTINGS['max_snap_distance_m']:break
            if int(j) in used:continue
            used.add(int(j));keep.append(i);selected.append(int(j));distances.append(float(distance[j]));break
    keep=np.asarray(keep,dtype=np.int64);selected=np.asarray(selected,dtype=np.int64)
    return dict(base_indices=keep,geometry_indices=selected,geometry_xyz=points[selected].copy(),
        original_xy=xy[keep].copy(),geometry_xy=points[selected,:2].copy(),descriptors=desc[keep].copy(),
        selected_voxel_rows=np.asarray(voxel_ids)[selected].copy(),selected_point_slots=np.asarray(point_slots)[selected].copy(),
        snap_distance_m=np.asarray(distances,dtype=float))
