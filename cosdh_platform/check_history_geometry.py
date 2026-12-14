"""CPU audit of dataset transforms. Does not validate neural feature warping."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np


def world_matrix(pose):
    # CARLA convention, constructed as independent elementary rotations.
    x,y,z,roll,yaw,pitch = map(float,pose)
    r,yaw,p = np.deg2rad([-roll,yaw,-pitch])
    rx=np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]])
    ry=np.array([[np.cos(p),0,np.sin(p)],[0,1,0],[-np.sin(p),0,np.cos(p)]])
    rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    t=np.eye(4);t[:3,:3]=rz@ry@rx;t[:3,3]=[x,y,z]
    return t


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--upstream-root',required=True)
    p.add_argument('--model_dir',required=True)
    p.add_argument('--output-dir',required=True)
    opt=p.parse_args()
    root=Path(opt.upstream_root).resolve()
    out=Path(opt.output_dir).resolve()
    assert not out.exists() or not any(out.iterdir()), 'Use new run directory'
    sys.path.insert(0,str(root))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.data_utils.datasets import build_dataset
    from history_dataset import HistoryDataset
    cfg=load_yaml(None,opt)
    for key in ['root_dir','test_dir','validate_dir']:
        if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(root/cfg[key])
    cfg['validate_dir']=cfg['test_dir'];cfg['fusion']['core_method']='intermediatelate'
    assert not cfg.get('noise_setting',{}).get('add_noise',False)
    base=build_dataset(cfg,visualize=True,train=False)
    assert not base.proj_first
    history=HistoryDataset(base,1)
    rows=[];start=0
    for scene,end in enumerate(base.len_record):
        for index in sorted(set([start+1,min(start+10,end-1)])):
            if index>=end:continue
            current=base.retrieve_base_data(index);past=base.retrieve_base_data(index-1)
            ego=next(iter(current));we=world_matrix(current[ego]['params']['lidar_pose'])
            item=history[index]
            ids=item['ego']['cav_id_list']
            for agent in ids[1:]:
                wp=world_matrix(past[agent]['params']['lidar_pose'])
                expected=np.linalg.inv(we)@wp
                j=ids.index(agent)
                # Pairwise [ego,j] is destination->source for grid sampling.
                pair=item['ego']['pairwise_t_matrix'][0,j]
                pair_error=float(np.max(np.abs(pair-np.linalg.inv(expected))))
                late=item[agent]['transformation_matrix']
                late_error=float(np.max(np.abs(late-expected)))
                points=np.array([[0,0,0,1],[10,0,0,1],[0,10,0,1],[10,5,1,1]],dtype=float).T
                direct=np.linalg.solve(we,wp@points)
                point_error=float(np.max(np.abs(late@points-direct)))
                wc=world_matrix(current[agent]['params']['lidar_pose'])
                move=float(np.linalg.norm(wc[:3,3]-wp[:3,3]))
                row=dict(frame=index,scenario_index=scene,agent=agent,
                         pairwise_inverse_error=pair_error,late_transform_error=late_error,
                         static_point_error=point_error,sender_translation_per_sample_m=move,
                         current_key=history.audit[-1]['current_key'],history_key=history.audit[-1]['history_key'])
                rows.append(row)
                assert max(pair_error,late_error,point_error)<1e-5,row
            print('Checked frame',index,'scene',scene,flush=True)
        start=end
    assert rows
    summary=dict(checked_agent_frames=len(rows),checked_scenes=len(set(r['scenario_index'] for r in rows)),
                 max_pairwise_inverse_error=max(r['pairwise_inverse_error'] for r in rows),
                 max_late_transform_error=max(r['late_transform_error'] for r in rows),
                 max_static_point_error=max(r['static_point_error'] for r in rows),
                 scope='Rigid matrix direction and static point consistency only; not feature resampling, moving-object compensation, physical frame interval or AP validation.',rows=rows)
    out.mkdir(parents=True,exist_ok=True)
    (out/'geometry.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
    print('HISTORY_GEOMETRY_OK')


if __name__=='__main__':main()
