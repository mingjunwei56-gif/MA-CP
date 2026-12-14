"""CPU-only source-geometry audit; does not infer radio conditions or timing."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import yaml


def sensor_position(path):
    data=yaml.safe_load(path.read_text(encoding='utf8'))
    pose=data['lidar_pose']
    if len(pose)!=6 or not all(math.isfinite(float(x)) for x in pose):raise ValueError('Invalid lidar_pose: '+str(path))
    return list(map(float,pose[:3]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--agent-frames-csv',required=True,type=Path)
    p.add_argument('--dataset-root',required=True,type=Path)
    p.add_argument('--frames',type=int,default=10)
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    if not 0<a.frames<=10:raise ValueError('Initial audit bounded to10frames')
    with a.agent_frames_csv.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    refs=[r for r in rows if r['is_reference_ego']=='1'][:a.frames]
    if len(refs)!=a.frames:raise ValueError('Insufficient frames')
    links=[];files={}
    for frame,ref in enumerate(refs):
        scene=ref['scene_id'];stamp=ref['timestamp_key'];ego=ref['agent_id']
        def read(agent):
            relative=Path(scene)/agent/(stamp+'.yaml');path=a.dataset_root/relative
            files[relative.as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
            return sensor_position(path)
        target=read(ego)
        for remote in rows:
            if remote['scene_id']!=scene or remote['timestamp_key']!=stamp or remote['agent_id']==ego:continue
            source=read(remote['agent_id'])
            links.append(dict(frame=frame,scene=scene,timestamp_key=stamp,sender=remote['agent_id'],receiver=ego,
                sender_lidar_xyz_m=source,receiver_lidar_xyz_m=target,
                lidar_origin_distance_m=math.dist(source,target),channel_condition='unknown',
                physical_time_s=None))
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'links.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in links),encoding='utf8')
    distances=[r['lidar_origin_distance_m'] for r in links]
    summary=dict(schema='channel-source-geometry-audit-v1',frames=len(refs),links=len(links),
        distance_m_min=min(distances) if distances else None,distance_m_max=max(distances) if distances else None,
        unknown_channel_conditions=len(links),physical_sampling_interval_s=None,
        source_yaml_sha256=files,manifest_sha256=hashlib.sha256(a.agent_frames_csv.read_bytes()).hexdigest(),
        scope='LiDAR-origin geometry only, not measured antenna position. Manifest pairs, not exact model/range-filtered graph. No LOS/blocker inference, physical timestamps, radio profile, pathloss-to-PER/rate mapping or detector changes.')
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    for k in ('frames','links','distance_m_min','distance_m_max','unknown_channel_conditions','physical_sampling_interval_s'):print(k+':',summary[k])
    print('CHANNEL_GEOMETRY_AUDIT_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
