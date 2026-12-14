"""Isolated B11-derived real-model conditional feature-channel pilot."""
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


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--upstream-root',required=True);p.add_argument('--model_dir',required=True)
    p.add_argument('--epoch',type=int,default=26);p.add_argument('--frames',type=int,default=10)
    p.add_argument('--output-dir',required=True);p.add_argument('--reference-result',required=True)
    p.add_argument('--udp-datagram-bytes',type=int,required=True);p.add_argument('--udp-safety-timeout-s',type=float,required=True)
    p.add_argument('--frame-period-ms',type=float,required=True);p.add_argument('--deadline-ms',type=float,required=True)
    p.add_argument('--budget-factor',type=float,required=True)
    p.add_argument('--case',choices=('clean','feature_loss'),required=True)
    p.add_argument('--retry-timeout-ms',type=float,required=True);p.add_argument('--max-attempts',type=int,required=True)
    p.add_argument('--delivery-dir',required=True);p.add_argument('--condition',choices=('LOS','NLOS'),required=True);p.add_argument('--mcs',type=int,choices=(10,20),required=True)
    p.add_argument('--frozen-profile',required=True);p.add_argument('--grant-policy',required=True)
    opt=p.parse_args();out=Path(opt.output_dir).resolve()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'general_comm_acceptance_b11'))
    from verify_acceptance_release import main as verify
    verify()
    if out.exists():raise FileExistsError(out)
    if not 0<opt.frames<=10:raise ValueError('Audit bounded to 1--10 frames')
    previous=json.loads(Path(opt.reference_result).read_text())
    if previous['completed_frames']!=opt.frames:raise ValueError('Reference must cover same frames')
    here=Path(__file__).resolve().parents[1]/'general_comm_acceptance_b11';platform=here.parents[1];upstream=Path(opt.upstream_root).resolve()
    for path in (platform,upstream,here.parent/'channel_interface_v1',here.parent/'channel_interface_udp_v1',
                 here.parent/'general_comm_events_v1',here.parent/'general_comm_sender_b1',here.parent/'general_comm_flow_b2',here.parent/'general_comm_model_b3',here.parent/'general_comm_frames_b4',here.parent/'general_comm_budget_b5',here.parent/'general_comm_recovery_b9',here.parent/'general_comm_reliable_flow_b10'):
        sys.path.insert(0,str(path))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.utils import eval_utils
    from wire import decode
    from slot_pilot_network import SlotPilotNetwork as ModelChannelNetwork,check_slot_timing as check_channel_recovery
    from udp_wire import UdpCarrier
    from reliable_model_bridge import ReliableModelBridge
    from acceptance_checks import check_predictions,check_recovery
    from frame_clock import FrameClock
    if not torch.cuda.is_available():raise RuntimeError('GPU needed')
    cfg=load_yaml(None,opt)
    for key in ('root_dir','validate_dir','test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():cfg[key]=str(upstream/cfg[key])
    cfg['validate_dir']=cfg['test_dir'];cfg['fusion']['core_method']='intermediatelate'
    if cfg.get('noise_setting',{}).get('add_noise',False):raise ValueError('Disable additional pose noise')
    config_path=Path(opt.model_dir)/'config.yaml';checkpoint=Path(opt.model_dir)/('net_epoch%d.pth'%opt.epoch)
    config_sha=sha(config_path);weight_sha=sha(checkpoint)
    model=train_utils.create_model(cfg);epoch,model=train_utils.load_saved_model(opt.model_dir,model,epoch=opt.epoch)
    model.cuda().eval();carrier=UdpCarrier(opt.udp_datagram_bytes,opt.udp_safety_timeout_s)
    messages=[]
    def deliver(payload,sender,receiver):
        restored,stats=carrier.deliver(payload,sender,receiver)
        # One logical service resource has exactly one transmitting job.
        active=[j for j in network.jobs.values() if j['state']=='transmitting']
        if len(active)!=1:raise AssertionError('Ambiguous carrier job')
        job=active[0]
        if restored[:4]==b'CIF1':
            meta,arrays=decode(restored);numeric=sum(a.nbytes for a in arrays.values())
        else:numeric=len(restored) # raw CI01 / ACK / NACK bodies
        messages.append(dict(kind=job['kind'],sender=str(sender),receiver=str(receiver),frame=job['frame'],
            message_id=job['message_id'],application_bytes=len(restored),payload_bytes=numeric,**stats))
        return restored,stats
    import math
    if not math.isfinite(opt.budget_factor) or opt.budget_factor<=0:raise ValueError('Positive budget factor required')
    if previous['arguments']['udp_datagram_bytes']!=opt.udp_datagram_bytes:raise ValueError('Reference datagram mismatch')
    if not math.isfinite(opt.frame_period_ms) or opt.frame_period_ms<=0:raise ValueError('Positive period required')
    rate=previous['total_udp_payload_bytes']*8/(opt.frames*opt.frame_period_ms*1000)*opt.budget_factor
    if opt.case!='clean':raise ValueError('No additional deterministic fault in channel pilot')
    network=ModelChannelNetwork(frozen_profile=opt.frozen_profile,grant_policy=opt.grant_policy,delivery_dir=opt.delivery_dir,condition=opt.condition,mcs=opt.mcs,datagram_bytes=opt.udp_datagram_bytes,rate_mbps=rate,carrier=deliver)
    config={'config_and_weight_sha256':np.frombuffer((config_sha+'\n'+weight_sha).encode('ascii'),dtype=np.uint8)}
    bridge=ReliableModelBridge(model,network,config,retry_timeout_ms=opt.retry_timeout_ms,max_attempts=opt.max_attempts)
    clock=FrameClock(network,period_ms=opt.frame_period_ms,deadline_ms=opt.deadline_ms)
    random.seed(303);np.random.seed(303);torch.manual_seed(303);torch.cuda.manual_seed_all(303)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    dataset=build_dataset(cfg,visualize=True,train=False)
    count=min(opt.frames,len(dataset))
    loader=DataLoader(Subset(dataset,range(count)),batch_size=1,num_workers=0,collate_fn=dataset.collate_batch_test,shuffle=False)
    scores={t:dict(tp=[],fp=[],gt=0,score=[]) for t in (.3,.5,.7)}
    gthash=hashlib.sha256();difference=0.;completed=0;verified=0
    try:
        with torch.no_grad():
            iterator=iter(loader)
            def generate(frame,time_ms):
                batch=next(iterator)
                if batch is None:raise ValueError('Empty frame')
                batch=train_utils.to_device(batch,torch.device('cuda'))
                bridge.capture_frame(batch,dataset,frame,bisect.bisect_right(dataset.len_record,frame))
            def detect(frame,time_ms):
                nonlocal difference,completed,verified
                reference,result=bridge.detect_frame(frame,time_ms)
                if network.expected_clean:
                    difference=max(difference,check_predictions(reference,result));verified+=1
                if not torch.equal(reference['gt_box_tensor'],result['gt_box_tensor']):raise AssertionError('GT changed')
                gt=result['gt_box_tensor'].detach().cpu().contiguous().numpy()
                gthash.update(str((frame,gt.shape)).encode());gthash.update(gt.tobytes())
                for t in scores:eval_utils.caluclate_tp_fp(result['pred_box_tensor'],result['pred_score'],result['gt_box_tensor'],scores,t)
                completed+=1
            clock_result=clock.run(count,on_generate=generate,on_deadline=detect)
        out.mkdir(parents=True);ap=eval_utils.eval_final_results(scores,str(out),'real_model_flow_unlimited')
        by_kind={}
        for message in messages:
            item=by_kind.setdefault(message['kind'],dict(messages=0,application_bytes=0,payload_bytes=0,udp_payload_bytes=0))
            item['messages']+=1
            for key in ('application_bytes','payload_bytes','udp_payload_bytes'):item[key]+=message[key]
        deps_ok=all(network.jobs[d]['completed_ms']<=e['tx_start_ms'] for e in network.events for d in e['dependencies'])
        summary=dict(schema='real-model-recovery-acceptance-v1',acceptance_case=opt.case,resolved_rate_mbps=rate,baseline_ap={k:previous[k] for k in ('ap30','ap50','ap70')},frame_clock=clock_result,completed_frames=completed,epoch=epoch,
            prediction_verified_frames=verified,prediction_max_abs_difference=difference if verified else None,
            max_requested_feature_difference=bridge.max_requested_feature_difference,
            gt_sha256=gthash.hexdigest(),ap30=ap[0],ap50=ap[1],ap70=ap[2],
            config_sha256=config_sha,checkpoint_sha256=weight_sha,
            network=network.summary(),all_dependencies_delivered_before_send=deps_ok,
            message_counts_and_bytes=by_kind,total_application_bytes=sum(m['application_bytes'] for m in messages),
            total_udp_payload_bytes=sum(m['udp_payload_bytes'] for m in messages),
            total_udp_datagrams=sum(m['udp_datagrams'] for m in messages),
            imported_sources=json.loads((here/'release_manifest.json').read_text(encoding='utf8'))['files'],
            upstream_source_sha256={name:sha(upstream/name) for name in (
                'opencood/models/point_pillar_comm_multiscale.py','opencood/models/fuse_modules/fusion_in_one.py',
                'opencood/models/comm_modules/where2comm.py','opencood/data_utils/post_processor/voxel_postprocessor.py')},
            arguments=vars(opt),reference_result_sha256=sha(opt.reference_result),
            scope='Actual CoSDH source capture, original demand reverse-warp/decoder halo selector, full asynchronous control/data graph and UDP, then receiver-only restored-input ego replay. Unlimited logical budget; zero source compute/propagation delay. Model centralized; second ego pass is a correctness prototype, no speed claim. Explicit logical frame period/deadline, not measured acquisition or deployment timing. No finite-budget AP, loss/retry, radio or PC5. Async envelope metadata/order differs from stage 1; compare like-for-like within this release.')
        if not deps_ok:raise AssertionError('Dependency violation')
        for key in ('completed_frames','gt_sha256','config_sha256','checkpoint_sha256'):
            if summary[key]!=previous[key]:raise AssertionError(('Reference mismatch',key))
        summary['reference_comparison']='GT/config/checkpoint matched unlimited baseline; AP intentionally evaluated without equivalence assertion'
        summary['deadline_input_counts']=dict(remote_scale_inputs_used=sum(r['remote_agents'] for r in bridge.used_counts),remote_scale_inputs_excluded=sum(r['excluded_remote_agents'] for r in bridge.used_counts),late_inputs_used=sum(r['used'] for r in bridge.late_counts),late_inputs_excluded=sum(not r['used'] for r in bridge.late_counts))
        summary['route_states_at_final_deadline']={sender:flow.summary() for sender,flow in bridge.flows.items()}
        summary['acceptance_checks']=check_channel_recovery(network,bridge.flows,bridge.used_counts,count,opt.case)
        summary['network']['scope']='FIFO logical service with explicit application retry actors; lost logical service charged, socket traffic only delivered jobs. All retry and feedback jobs retained.'
        summary['network']['loss_audit']['scope']='Deterministic whole-message erasure fixture; no actual radio loss. Explicit retransmissions scheduled and charged by recovery actors.'
        summary['scope']='Bounded model recovery acceptance, clean per-frame prediction check or single feature-message loss. New control ACK overhead and raw CI01 feature transport scope; not directly comparable byte-for-byte to older interfaces. Source compute/propagation zero. No pose error, radio, hardware claim or AP sensitivity sweep. Actual localhost UDP; logical rate derived from old B4 held fixed as a test budget, not recalibrated throughput.'
        summary['schema']='real-model-reserved-slot-channel-v1'
        summary['scope']='Real CoSDH capture and receiver-only restored-input replay. All declared controls/ACKs/features/late boxes TB-gated before actual localhost UDP; causal dependencies and receiver-only replay retained. Conditional reciprocal flat reference TBLER, no radio calibration, SCI/HARQ/interference. Existing logical FIFO budget/100ms clocks are sensitivity assumptions, NOT derived from PHY TB slots; no new airtime model. Failed routes and deadline exclusions retained. No full-vs-incremental comparison.'
        summary['scope']='Real model complete-interface gate with reserved slot timing. One shared10PRB TB grant per0.5ms slot is conditional scheduler assumption, not observed MAC service. Actual serialized TB count replaces Mbps duration. Existing100ms source/deadline/retry settings retained as assumptions; no equivalence expected despite lossless LOS because inputs can miss deadlines. No queue sweep/HARQ/SCI errors/interference/calibrated PC5. Stop at final deadline; future service plans not completed traffic.'
        summary['resolved_rate_mbps']=None
        summary['legacy_budget_factor_ignored']=opt.budget_factor
        (out/'slot_service_plans.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in network.service_events),encoding='utf8')
        summary['network']['scope']=summary['scope']
        summary['network']['loss_audit']['scope']=network.summary()['loss_audit']['scope']
        if all(p==1. for _,p in network.lookup.values()) and summary['deadline_input_counts']['late_inputs_used']!=0:raise AssertionError('Erased late input used')
        summary['new_source_sha256']={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
        (out/'tb_events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in network.tb_events),encoding='utf8')
        (out/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        for name,rows in (('messages.jsonl',messages),('event_timeline.jsonl',network.events),('used_features.jsonl',bridge.used_counts),('frame_clock.jsonl',clock.events),('used_late.jsonl',bridge.late_counts),('erased_messages.jsonl',network.losses),('recovery_events.jsonl',[dict(sender=sender,scale=scale,**event) for sender,flow in bridge.flows.items() for scale,link in flow.links.items() for event in link.events])):
            (out/name).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
        import subprocess
        subprocess.run([sys.executable,str(here/'print_summary.py'),str(out/'result.json')],check=True)
        print('MODEL_SLOT_MODEL_OK',out/'result.json')
    finally:bridge.close();carrier.close()


if __name__=='__main__':main()
