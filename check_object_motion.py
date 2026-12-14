"""Read-only label motion audit. BEV IoU is diagnostic, not detector AP."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--upstream-root',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--output-dir',required=True)
    opt=p.parse_args()
    sys.path.insert(0,str(Path(opt.upstream_root).resolve()))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from shapely.geometry import Polygon
    from check_history_geometry import world_matrix
    out=Path(opt.output_dir)
    assert not out.exists() or not any(out.iterdir()), 'Use new run directory'
    records=list(csv.DictReader(open(opt.manifest,encoding='utf-8-sig')))
    scenes=sorted({r['scene_id'] for r in records})
    rows=[];fields=[];pairs=0

    def labels(entries):
        objects={};params={}
        for r in sorted(entries,key=lambda r:r['agent_id']):
            data=load_yaml(r['yaml_path']);params[r['agent_id']]=data
            objects.update({str(k):v for k,v in data['vehicles'].items()})
        return objects,params

    def center(o):
        return np.asarray(o['location'],float)+np.asarray(o.get('center',[0,0,0]),float)

    def polygon(o):
        ex,ey=map(float,o['extent'][:2]);yaw=np.deg2rad(float(o['angle'][1]))
        rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        corners=np.array([[-ex,-ey],[-ex,ey],[ex,ey],[ex,-ey]])@rot.T+center(o)[:2]
        return Polygon(corners)

    for scene in scenes:
        data=[r for r in records if r['scene_id']==scene]
        keys=sorted({r['timestamp_key'] for r in data if r['is_reference_ego']=='1'})
        for k in sorted({1,min(10,len(keys)-1)}):
            if not 0<k<len(keys):continue
            old,oldparams=labels([r for r in data if r['timestamp_key']==keys[k-1]])
            new,newparams=labels([r for r in data if r['timestamp_key']==keys[k]])
            ego=next(r['agent_id'] for r in data if r['is_reference_ego']=='1')
            world_to_ego=np.linalg.inv(world_matrix(newparams[ego]['lidar_pose']))
            for agent,params in newparams.items():
                evidence={key:value for key,value in params.items()
                          if any(t in key.lower() for t in ['time','speed','velocity','delta'])}
                fields.append(dict(scene=scene,key=keys[k],agent=agent,metadata=evidence))
            for object_id in sorted(old.keys()&new.keys()):
                a,b=old[object_id],new[object_id]
                ca,cb=center(a),center(b)
                pos=world_to_ego@np.r_[cb,1]
                if not (-140.8<=pos[0]<=140.8 and -38.4<=pos[1]<=38.4):continue
                pa,pb=polygon(a),polygon(b)
                union=pa.union(pb).area
                yawdiff=(float(b['angle'][1])-float(a['angle'][1])+180)%360-180
                rows.append(dict(scene=scene,previous_key=keys[k-1],current_key=keys[k],
                                 object_id=object_id,displacement_xy_m=float(np.linalg.norm(cb[:2]-ca[:2])),
                                 yaw_change_degrees=yawdiff,
                                 historical_vs_current_gt_bev_iou=pa.intersection(pb).area/union if union else 0))
            pairs+=1
    assert rows
    displacement=np.array([r['displacement_xy_m'] for r in rows])
    ious=np.array([r['historical_vs_current_gt_bev_iou'] for r in rows])
    summary=dict(sampled_frame_pairs=pairs,matched_in_range_object_pairs=len(rows),
                 displacement_median_m=float(np.median(displacement)),
                 displacement_p90_m=float(np.quantile(displacement,.9)),
                 displacement_max_m=float(displacement.max()),
                 gt_bev_iou_median=float(np.median(ious)),fraction_gt_bev_iou_below_07=float(np.mean(ious<.7)),
                 frame_interval_seconds=None,
                 scope='Two adjacent pairs per scene; same object IDs merged across annotation sources, centers follow upstream location+center. Current XY range. World BEV boxes ignore pitch/roll. Not detector AP or full dataset estimate.',
                 metadata_examples=fields[:8])
    out.mkdir(parents=True,exist_ok=True)
    with (out/'object_motion.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));print('OBJECT_MOTION_OK')


if __name__=='__main__':main()
