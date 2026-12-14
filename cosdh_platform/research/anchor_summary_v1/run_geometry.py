"""Ten-frame real-feature geometry/byte pilot. No AP, training or temporal correction."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from anchors import propose, encode_summary, decode_summary, encode_correction, decode_correction
from registration import register, matrix, SETTINGS
from release import HERE, ROOT, verify, sha

CONDITIONS = [('clean_age0',0,0.,0.),('noisy_age0',0,.2,.5),('noisy_age1',1,.2,.5)]

def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def pose_error(estimate, truth):
    import numpy as np
    angle=lambda t: np.arctan2(t[1,0],t[0,0])
    yaw=(angle(estimate)-angle(truth)+np.pi)%(2*np.pi)-np.pi
    return dict(xy_m=float(np.linalg.norm(estimate[:2,3]-truth[:2,3])),yaw_deg=float(abs(np.rad2deg(yaw))))


def extract(model, batch):
    """Observe first local pre-compressor feature without modifying original forward."""
    captures=[]
    def capture(module,inputs):
        captures.append(inputs[0].detach().cpu().numpy().copy())
    handle=model.naive_compressor_list[0].register_forward_pre_hook(capture)
    try:
        model(batch['ego'])
    finally:
        handle.remove()
    if len(captures)!=1:
        raise AssertionError('Expected one original scale0 compressor input')
    return captures[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=('plan','smoke'),default='plan')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    release=verify()
    if args.task=='plan':
        print('Fixed CoSDH epoch26,10 common frames each: clean_age0,noisy_age0,noisy_age1; noisy xy std0.2m/axis,yaw std0.5deg,seed303.')
        print('Only geometry/byte audit. Max128 receiver anchors,16D int8 descriptors,1cm XY. No detector AP, no training.')
        return
    if os.environ.get('PYTHONHASHSEED')!='0':
        os.execve(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED='0'))
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7')
    os.environ['MPLBACKEND']='Agg'
    diag=ROOT/'cosdh_platform/experiments/selection_alignment_diagnostic_v1'
    parent=ROOT/'cosdh_platform/experiments/joint_spatiotemporal_v1'
    sys.path.insert(0,str(diag))
    sys.path.insert(0,str(parent))
    # The helper is imported by explicit file path to avoid this release.py.
    import importlib.util
    spec=importlib.util.spec_from_file_location('anchor_baseline_release',parent/'release.py')
    baseline_release=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline_release)
    from diagnostic_dataset import DiagnosticDataset
    from joint_dataset import common_indices, tree_hash
    import numpy as np
    import torch
    from torch.utils.data import DataLoader,Subset
    def seed_data(seed):
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    if not torch.cuda.is_available():
        raise RuntimeError('Real-data smoke requires the server cosdh CUDA environment')
    upstream=ROOT/'CoSDH-main'
    model_dir=upstream/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    baseline=baseline_release.check_baseline(model_dir)
    original_sources=baseline_release.source_hashes(upstream)
    sys.path.insert(0,str(upstream))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils
    from opencood.data_utils.datasets import build_dataset
    cfg=load_yaml(None,argparse.Namespace(model_dir=str(model_dir)))
    for key in ('root_dir','validate_dir','test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():
            cfg[key]=str(upstream/cfg[key])
    cfg['validate_dir']=cfg['test_dir']
    cfg['fusion']['core_method']='intermediatelate'
    if cfg.get('noise_setting',{}).get('add_noise',False) or 'box_align' in cfg:
        raise ValueError('Disable original noise/correction')
    model=train_utils.create_model(cfg)
    state=torch.load(model_dir/'net_epoch26.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    bounds=cfg['model']['args']['lidar_range']
    feature_id='cosdh26:'+sha(model_dir/'net_epoch26.pth')+':scale0:group16-pool3-centroid-v1'
    out=(args.output_dir or HERE/'runs'/('smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    save(out/'provenance.json',dict(release_sha256=release,baseline=baseline,original_source_sha256=original_sources,
        registration=SETTINGS,proposal=dict(max_anchors=128,descriptor_dim=16,separation_m=2,coordinate_step_m=.01),
        conditions=CONDITIONS,seed=303,frames_each=10,
        training=False,AP_evaluated=False,feature_id=feature_id))
    results={}
    with (out/'frames.jsonl').open('w',encoding='utf-8') as log, torch.no_grad():
        for condition,age,xy_std,yaw_std in CONDITIONS:
            seed_data(303)
            base=build_dataset(cfg,visualize=True,train=False)
            ds=DiagnosticDataset(base,dict(age_frames=age,xy_std_m_per_axis=xy_std,yaw_std_deg=yaw_std,seed=303))
            indices=common_indices(base.len_record,5)
            if len(indices)!=2090:
                raise ValueError('Original common2090 frame set required')
            indices=indices[:10]
            loader=DataLoader(Subset(ds,indices),batch_size=1,num_workers=0,shuffle=False,collate_fn=ds.collate_batch_test)
            rows=[]
            for position,raw in enumerate(loader):
                if raw is None:
                    raise ValueError('Missing common frame')
                index=indices[position]
                batch=train_utils.to_device(raw,torch.device('cuda'))
                fingerprint=tree_hash(batch)
                start=time.perf_counter()
                features=extract(model,batch)
                ego=batch['ego']
                ids=ego['cav_id_list']
                n=int(ego['record_len'][0])
                if features.shape[0]!=n or len(ids)!=n:
                    raise AssertionError('Local feature/agent ordering differs')
                local=[propose(f,bounds) for f in features]
                feedback=encode_summary(*local[0],receiver_id=ids[0],frame=index,time_ms=index*100.,feature_id=feature_id)
                _,target_xy,target_desc=decode_summary(feedback,receiver_id=ids[0],frame=index,feature_id=feature_id)
                pair=ego['pairwise_t_matrix'][0].detach().cpu().numpy()
                for agent in range(1,n):
                    initial=pair[agent,0].copy() # original convention source->destination
                    _,audit=register(*local[agent],target_xy,target_desc,initial,seed=303+index)
                    response=encode_correction(audit['delta'],feedback,sender_id=ids[agent],receiver_id=ids[0],frame=index)
                    delta=decode_correction(response,feedback,sender_id=ids[agent],receiver_id=ids[0],frame=index)
                    corrected=matrix(delta)@initial
                    # Evaluation-only: no clean state enters propose/encode/register/decode.
                    truth=ds.clean_snapshot['ego']['pairwise_t_matrix'][agent,0]
                    before,after=pose_error(initial,truth),pose_error(corrected,truth)
                    row=dict(condition=condition,age=age,frame=index,sender_id=str(ids[agent]),receiver_id=str(ids[0]),
                        summary_age_at_encode_ms=0,remote_observation_age_ms=age*100,
                        receiver_anchor_count=len(target_xy),sender_anchor_count=len(local[agent][0]),
                        summary_application_bytes=len(feedback),correction_application_bytes=len(response),
                        initial_transform=initial.tolist(),decoded_delta=delta.tolist(),registration=audit,
                        metric_before=before,metric_after=after)
                    rows.append(row)
                    log.write(json.dumps(row,allow_nan=False)+'\n')
                # One file per frame, not per point. Keep the exact on-wire summary for audit.
                (out/f'{condition}_frame{index}_summary.bin').write_bytes(feedback)
                if tree_hash(batch)!=fingerprint:
                    raise AssertionError('Anchor pilot mutated original batch')
                print(f'{condition} frame{position+1}/10 agents={n} summary_bytes={len(feedback)} wall_s={time.perf_counter()-start:.3f}',flush=True)
            if not rows:
                raise ValueError('No selected remote links')
            results[condition]=dict(frames=len(indices),checked_agent_frames=len(rows),accepted=sum(r['registration']['accepted'] for r in rows),
                reasons=dict(Counter(r['registration']['reason'] for r in rows)),
                mean_xy_before_m=float(np.mean([r['metric_before']['xy_m'] for r in rows])),
                mean_xy_after_m=float(np.mean([r['metric_after']['xy_m'] for r in rows])),
                mean_yaw_before_deg=float(np.mean([r['metric_before']['yaw_deg'] for r in rows])),
                mean_yaw_after_deg=float(np.mean([r['metric_after']['yaw_deg'] for r in rows])),
                translation_improved=sum(r['metric_after']['xy_m']<r['metric_before']['xy_m']-1e-9 for r in rows),
                translation_worsened=sum(r['metric_after']['xy_m']>r['metric_before']['xy_m']+1e-9 for r in rows),
                yaw_improved=sum(r['metric_after']['yaw_deg']<r['metric_before']['yaw_deg']-1e-9 for r in rows),
                yaw_worsened=sum(r['metric_after']['yaw_deg']>r['metric_before']['yaw_deg']+1e-9 for r in rows),
                unicast_summary_bytes=sum(r['summary_application_bytes'] for r in rows),
                returned_correction_bytes=sum(r['correction_application_bytes'] for r in rows))
    if any(not torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items()):
        raise AssertionError('Original model changed')
    if baseline_release.source_hashes(upstream)!=original_sources or any(sha(Path(p))!=v for p,v in baseline.items()):
        raise AssertionError('Original source/checkpoint changed')
    verify()
    scope=('Real frozen local BEV features; serialized receiver anchors and returned SE2 delta. Estimated noisy pose only enters registration; clean poses only evaluate errors. '
        'No learned descriptor, GT/static labels, temporal compensation, coarse semantic layer, AP, packet loss, actual sockets or radio. '
        'Feedback instant; age0/1 affects remote observations only. Record-index100ms convention; no wall-clock deadline claim. '
        'Application lengths count full binary+JSON+CRC, repeated unicast per neighbor. Initial pose transport/config/session/ACK/retry/network headers excluded; not complete deployment or net communication savings.')
    save(out/'result.json',dict(status='ANCHOR_GEOMETRY_SMOKE_COMPLETED',results=results,scope=scope))
    for condition,row in results.items():
        print(condition,'accepted/checked:',row['accepted'],row['checked_agent_frames'],'xy_before/after:',round(row['mean_xy_before_m'],6),round(row['mean_xy_after_m'],6),
            'yaw_before/after:',round(row['mean_yaw_before_deg'],6),round(row['mean_yaw_after_deg'],6),'reasons:',row['reasons'])
        print('unicast_feedback/correction_bytes:',row['unicast_summary_bytes'],row['returned_correction_bytes'])
    print('ANCHOR_GEOMETRY_SMOKE_COMPLETED',out/'result.json',flush=True)


if __name__=='__main__':
    main()
