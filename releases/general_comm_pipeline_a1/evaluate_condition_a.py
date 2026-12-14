"""Condition A: full message event workflow over UDP, unlimited logical service."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import random
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--upstream-root',required=True);p.add_argument('--model_dir',required=True)
    p.add_argument('--epoch',type=int,default=26);p.add_argument('--frames',type=int,default=10)
    p.add_argument('--output-dir',required=True);p.add_argument('--verify-predictions',action='store_true')
    p.add_argument('--udp-datagram-bytes',required=True,type=int)
    p.add_argument('--udp-safety-timeout-s',required=True,type=float)
    p.add_argument('--reference-interface-result',required=True)
    opt=p.parse_args();out=Path(opt.output_dir).resolve()
    from verify_pipeline_release import main as verify_release
    verify_release()
    if out.exists():raise FileExistsError('Use a new run directory')
    if not 0<opt.frames<=10:raise ValueError('Condition A acceptance is limited to 1--10 frames')
    if not Path(opt.reference_interface_result).is_file():raise FileNotFoundError(opt.reference_interface_result)
    platform_root=Path(__file__).resolve().parents[2];upstream=Path(opt.upstream_root).resolve()
    sys.path.insert(0,str(platform_root));sys.path.insert(0,str(upstream))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'channel_interface_v1'))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'channel_interface_udp_v1'))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'general_comm_events_v1'))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils,inference_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.utils import eval_utils
    from event_interface import EventCompleteInterface
    config_path=Path(opt.model_dir)/'config.yaml'
    checkpoint=Path(opt.model_dir)/('net_epoch%d.pth'%opt.epoch)
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    cfg=load_yaml(None,opt)
    for key in ('root_dir','validate_dir','test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(upstream/cfg[key])
    cfg['validate_dir']=cfg['test_dir'];cfg['fusion']['core_method']='intermediatelate'
    if cfg.get('noise_setting',{}).get('add_noise',False):raise ValueError('Disable noise for interface audit')
    if not torch.cuda.is_available():raise RuntimeError('GPU required for this evaluator')
    model=train_utils.create_model(cfg)
    epoch,model=train_utils.load_saved_model(opt.model_dir,model,epoch=opt.epoch);model.cuda().eval()
    adapter=EventCompleteInterface(model,digest(config_path),digest(checkpoint),opt.udp_datagram_bytes,opt.udp_safety_timeout_s)
    random.seed(303);np.random.seed(303);torch.manual_seed(303);torch.cuda.manual_seed_all(303)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    dataset=build_dataset(cfg,visualize=True,train=False)
    count=len(dataset) if opt.frames==0 else min(len(dataset),opt.frames)
    loader=DataLoader(Subset(dataset,range(count)),batch_size=1,num_workers=0,
                      collate_fn=dataset.collate_batch_test,shuffle=False)
    stats={t:dict(tp=[],fp=[],gt=0,score=[]) for t in (.3,.5,.7)}
    gt_hash=hashlib.sha256();verified=0;difference=0.;completed=0
    try:
        with torch.no_grad():
            for frame,batch in enumerate(loader):
                if batch is None:raise ValueError('Empty frame')
                batch=train_utils.to_device(batch,torch.device('cuda'))
                adapter.begin_frame(frame,bisect.bisect_right(dataset.len_record,frame))
                reference=None
                if opt.verify_predictions:
                    adapter.enabled=False
                    reference=inference_utils.inference_late_fusion(batch,model,dataset)
                    adapter.enabled=True
                result=adapter.infer(batch,model,dataset)
                if reference is not None:
                    for key in ('pred_box_tensor','pred_score','gt_box_tensor'):
                        a,b=reference[key],result[key]
                        if (a is None)!=(b is None):raise AssertionError((frame,key,'presence'))
                        if a is None:continue
                        if a.shape!=b.shape:raise AssertionError((frame,key,'shape',a.shape,b.shape))
                        error=float((a-b).abs().max()) if a.numel() else 0.
                        difference=max(difference,error)
                        if not torch.allclose(a,b,atol=1e-5,rtol=1e-5):raise AssertionError((frame,key,error))
                    verified+=1
                gt=result['gt_box_tensor'].detach().cpu().contiguous().numpy()
                gt_hash.update(str((frame,gt.shape)).encode());gt_hash.update(gt.tobytes())
                for threshold in stats:
                    eval_utils.caluclate_tp_fp(result['pred_box_tensor'],result['pred_score'],result['gt_box_tensor'],stats,threshold)
                completed+=1
                if completed%100==0:print('Completed',completed,flush=True)
        out.mkdir(parents=True)
        ap=eval_utils.eval_final_results(stats,str(out),'events_condition_a')
        ledger=adapter.ledger.summary()
        events=adapter.ledger.events
        network=adapter.ledger.network_summary()
        expected_fragment_bytes=sum(e['application_bytes']+28*((e['application_bytes']+opt.udp_datagram_bytes-29)//(opt.udp_datagram_bytes-28)) for e in events)
        if network['udp_payload_bytes']!=expected_fragment_bytes:raise AssertionError('UDP byte accounting mismatch')
        if network['messages']!=ledger['messages']:raise AssertionError('Message bypass detected')
        summary=dict(schema='general-comm-condition-a-v1',completed_frames=completed,epoch=epoch,
            gt_sha256=gt_hash.hexdigest(),ap30=ap[0],ap50=ap[1],ap70=ap[2],
            prediction_verified_frames=verified,prediction_max_abs_difference=difference if verified else None,
            complete_application_ledger=ledger,
            udp_transport=network,
            event_network=adapter.ledger.event_summary(),
            feature_only_previous_scope=adapter.totals,
            config_sha256=digest(config_path),checkpoint_sha256=digest(checkpoint),
            source_sha256={p.name:digest(p) for p in Path(__file__).resolve().parent.glob('*.py')},
            parent_source_sha256={p.name:digest(p) for p in (Path(__file__).resolve().parent.parent/'channel_interface_v1').glob('*.py')},
            imported_platform_sha256={name:digest(platform_root/name) for name in ('demand_incremental_transport.py','incremental_codec.py','udp_fragments.py')},
            arguments=vars(opt),
            scope='Condition A event bridge, unlimited logical budget and zero loss; not a finite-budget detector orchestrator. Same declared application interface as channel_interface_v1; every message delivered through actual bidirectional localhost UDP before consumption. No packet loss/rate/deadline policy or radio model. Model remains centralized; static config preprovisioned and localization estimates ideal. UDP safety timeout/pacing are functional controls; wall time is not wireless latency. Actual UDP payload includes fragment headers; excludes UDP/IP/link/security overhead.')
        reference_record=json.loads(Path(opt.reference_interface_result).read_text())
        for key in ('completed_frames','gt_sha256','ap30','ap50','ap70','config_sha256','checkpoint_sha256'):
            if summary[key]!=reference_record[key]:raise AssertionError(('UDP baseline mismatch',key))
        if summary['complete_application_ledger']!=reference_record['complete_application_ledger']:
            raise AssertionError('Application accounting changed')
        for key in ('messages','udp_datagrams','udp_payload_bytes','udp_fragment_header_bytes'):
            if summary['udp_transport'][key]!=reference_record['udp_transport'][key]:raise AssertionError(('UDP accounting changed',key))
        summary['reference_interface_result_sha256']=digest(opt.reference_interface_result)
        summary['release_dependency_sha256']=json.loads((Path(__file__).resolve().parent/'release_manifest.json').read_text(encoding='utf8'))['files']
        summary['reference_interface_comparison']='AP, GT, checkpoint/config and complete message/UDP accounting match'
        (out/'event_timeline.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in adapter.ledger.network.events),encoding='utf8')
        (out/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        with (out/'messages.jsonl').open('w',encoding='utf8') as f:
            for event in events:f.write(json.dumps(event)+'\n')
        (out/'feature_messages.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in adapter.events),encoding='utf8')
        print(json.dumps(summary,indent=2));print('GENERAL_COMM_CONDITION_A_OK')
    finally:adapter.close()


if __name__=='__main__':main()
