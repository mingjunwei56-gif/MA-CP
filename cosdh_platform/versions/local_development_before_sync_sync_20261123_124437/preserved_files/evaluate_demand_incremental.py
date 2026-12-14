"""Isolated fixed-checkpoint baseline evaluation, upstream source untouched."""
import argparse
import bisect
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--upstream-root', required=True)
    p.add_argument('--model_dir', required=True)
    p.add_argument('--epoch', type=int, default=26)
    p.add_argument('--mode', choices=['ego', 'collaborative'], required=True)
    p.add_argument('--frames', type=int, default=10)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--verify-feature-roundtrip', action='store_true')
    p.add_argument('--feature-transport', action='store_true')
    p.add_argument('--packet-loss', type=float, default=0.0)
    p.add_argument('--comm-seed', type=int, default=303)
    p.add_argument('--late-message-erasure', action='store_true')
    p.add_argument('--late-message-loss', type=float, default=0.0)
    p.add_argument('--verify-late-roundtrip', action='store_true')
    p.add_argument('--history-delay-frames', type=int, default=None)
    p.add_argument('--disable-late-fusion', action='store_true',
                   help='Keep ego intermediate fusion; exclude all remote detection results.')
    p.add_argument('--save-frame-diagnostics', action='store_true')
    p.add_argument('--pose-error', action='store_true')
    p.add_argument('--position-std', type=float, default=0.0)
    p.add_argument('--yaw-std', type=float, default=0.0)
    p.add_argument('--pose-seed', type=int, default=303)
    p.add_argument('--save-message-trace', action='store_true')
    p.add_argument('--logical-transport', action='store_true')
    p.add_argument('--logical-rate-mbps', type=float, default=float('inf'))
    p.add_argument('--logical-period-ms', type=float, default=100)
    p.add_argument('--logical-deadline-ms', type=float, default=100)
    p.add_argument('--late-cv-mode', choices=['off','identity','constant_velocity'], default='off')
    p.add_argument('--cv-match-distance-m', type=float, default=None,
                   help='Explicit experimental association gate; not a deployment-derived parameter.')
    p.add_argument('--verify-incremental-predictions',action='store_true')
    p.add_argument('--audit-drop-first-ack',action='store_true',
                   help='Protocol audit only: erase one ACK, recover before inference; no deadline or radio model.')
    p.add_argument('--udp-loopback',action='store_true')
    p.add_argument('--udp-receiver-process',action='store_true')
    p.add_argument('--deadline-audit',choices=['off','all_on_time','first_late'],default='off',
                   help='Synthetic fusion eligibility audit only; not a wireless timing model')
    p.add_argument('--delivery-trace',help='Exact workload complete-message timing JSON; no default network parameters')
    p.add_argument('--save-udp-snapshots',action='store_true',
                   help='Export at most 10 frames of first directed route/scale for independent-process transport test.')
    p.add_argument('--udp-datagram-bytes',type=int)
    p.add_argument('--udp-retry-timeout-ms',type=float)
    p.add_argument('--udp-drop-first-ack',action='store_true')
    opt = p.parse_args()
    if opt.delivery_trace:
        assert opt.deadline_audit=='off' and not opt.udp_loopback and not opt.audit_drop_first_ack
        assert not opt.verify_incremental_predictions, 'Timing replay may intentionally change predictions'
    if opt.deadline_audit!='off':
        assert not opt.udp_loopback and not opt.audit_drop_first_ack, 'Isolate fusion gate audit'
        assert 0<opt.frames<=10
        assert opt.deadline_audit!='first_late' or not opt.verify_incremental_predictions
    assert not opt.udp_receiver_process or opt.udp_loopback
    if opt.save_udp_snapshots:assert 0<opt.frames<=10, 'Bound snapshot export to a small run'
    if opt.udp_loopback:
        assert not opt.audit_drop_first_ack
        assert opt.udp_datagram_bytes is not None and opt.udp_retry_timeout_ms is not None
    else:
        assert opt.udp_datagram_bytes is None and opt.udp_retry_timeout_ms is None and not opt.udp_drop_first_ack
    assert opt.mode=='collaborative' and opt.history_delay_frames is None
    assert opt.late_cv_mode=='off' and not opt.pose_error
    assert not opt.logical_transport and not opt.feature_transport and not opt.verify_feature_roundtrip
    assert not opt.late_message_erasure and not opt.verify_late_roundtrip and not opt.disable_late_fusion
    assert 0 <= opt.packet_loss <= 1
    assert not opt.verify_feature_roundtrip or opt.packet_loss == 0
    assert opt.packet_loss == 0 or opt.feature_transport
    assert 0 <= opt.late_message_loss <= 1
    assert opt.late_message_loss == 0 or opt.late_message_erasure
    assert not opt.late_message_erasure or opt.mode == 'collaborative'
    assert not opt.verify_feature_roundtrip or opt.late_message_loss == 0
    assert not opt.verify_late_roundtrip or (opt.late_message_erasure and opt.late_message_loss == 0 and opt.packet_loss == 0)
    assert not opt.disable_late_fusion or (opt.mode == 'collaborative' and not opt.late_message_erasure and not opt.verify_feature_roundtrip and not opt.verify_late_roundtrip)
    assert opt.position_std >= 0 and opt.yaw_std >= 0
    assert opt.pose_error or (opt.position_std == 0 and opt.yaw_std == 0)
    assert not opt.save_message_trace or opt.feature_transport
    if opt.logical_transport:
        assert opt.mode=='collaborative' and not opt.feature_transport and not opt.verify_feature_roundtrip
        assert not opt.late_message_erasure and not opt.verify_late_roundtrip
        assert opt.history_delay_frames is None and not opt.pose_error
    if opt.pose_error:
        assert opt.mode == 'collaborative'
    if opt.history_delay_frames is not None:
        assert opt.history_delay_frames >= 0 and opt.mode == 'collaborative'
    if opt.late_cv_mode != 'off':
        assert opt.mode == 'collaborative' and opt.history_delay_frames is not None
        assert not opt.disable_late_fusion and not opt.pose_error and not opt.logical_transport
        assert not opt.feature_transport and not opt.verify_feature_roundtrip
        assert not opt.late_message_erasure and not opt.verify_late_roundtrip
        assert opt.cv_match_distance_m is not None and np.isfinite(opt.cv_match_distance_m) and opt.cv_match_distance_m > 0
    else:
        assert opt.cv_match_distance_m is None, 'Association gate requires late CV mode'
    out = Path(opt.output_dir).resolve()
    assert not out.exists() or not any(out.iterdir()), 'Use a new empty run directory'
    upstream = Path(opt.upstream_root).resolve()
    sys.path.insert(0, str(upstream))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils, inference_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.utils import eval_utils
    assert torch.cuda.is_available()
    cfg = load_yaml(None, opt)
    # Resolve original relative data paths without changing the working directory.
    for key in ['root_dir', 'validate_dir', 'test_dir']:
        if key in cfg and not Path(cfg[key]).is_absolute():
            cfg[key] = str(upstream / cfg[key])
    cfg['validate_dir'] = cfg['test_dir']
    cfg['fusion']['core_method'] = 'intermediatelate'
    model = train_utils.create_model(cfg)
    epoch, model = train_utils.load_saved_model(opt.model_dir, model, epoch=opt.epoch)
    model.cuda().eval()
    from demand_incremental_transport import DemandIncrementalTransport as IncrementalTransport
    if opt.udp_loopback:
        if opt.udp_receiver_process:
            from udp_process_session import ProcessUdpSession as UdpIncrementalSession
        else:
            from udp_incremental_session import UdpIncrementalSession
        udp_control={} if opt.udp_drop_first_ack else None
        incremental=IncrementalTransport(model,session_factory=lambda:UdpIncrementalSession(
            opt.udp_datagram_bytes,opt.udp_retry_timeout_ms/1000,udp_control))
    elif opt.audit_drop_first_ack:
        from reliable_incremental import AckLossAuditSession
        audit_control={}
        incremental=IncrementalTransport(model,session_factory=lambda:AckLossAuditSession(audit_control))
    else:
        incremental=IncrementalTransport(model)
    incremental.capture_udp_snapshots=opt.save_udp_snapshots
    incremental.deadline_audit=opt.deadline_audit
    if opt.delivery_trace:
        from delivery_trace import DeliveryTrace
        incremental.delivery_trace=DeliveryTrace(opt.delivery_trace)
    cv_adapter = None
    if opt.late_cv_mode != 'off':
        from late_cv import LateConstantVelocity
        cv_adapter = LateConstantVelocity(opt.late_cv_mode,opt.cv_match_distance_m)
    logical = None
    if opt.logical_transport:
        from logical_transport import LogicalTransport
        logical=LogicalTransport(model,opt.logical_rate_mbps,opt.logical_period_ms,opt.logical_deadline_ms)
    late_adapter = None
    if opt.late_message_erasure:
        from late_transport import LateMessageErasure
        late_adapter = LateMessageErasure(opt.late_message_loss,opt.comm_seed)
    adapter = None
    if opt.verify_feature_roundtrip or opt.feature_transport:
        assert opt.mode == 'collaborative'
        from feature_transport import FeatureRoundtrip
        adapter = FeatureRoundtrip(model,opt.packet_loss,opt.comm_seed)
        adapter.enabled = True
    verified = 0
    max_difference = 0.0
    random.seed(303)
    np.random.seed(303)
    torch.manual_seed(303)
    torch.cuda.manual_seed_all(303)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dataset = build_dataset(cfg, visualize=True, train=False)
    history_dataset = None
    if opt.history_delay_frames is not None:
        assert not cfg.get('noise_setting',{}).get('add_noise',False), 'Disable pose noise for isolated delay test'
        from history_dataset import HistoryDataset
        history_dataset = HistoryDataset(dataset,opt.history_delay_frames)
        dataset = history_dataset
    # History chooses observations and clean historical poses first. Pose error
    # then changes alignment estimates only, preserving current GT and links.
    pose_dataset = None
    if opt.pose_error:
        assert not cfg.get('noise_setting',{}).get('add_noise',False)
        from pose_dataset import PoseErrorDataset
        pose_dataset = PoseErrorDataset(dataset,opt.position_std,opt.yaw_std,opt.pose_seed)
        dataset = pose_dataset
    count = len(dataset) if opt.frames == 0 else min(opt.frames, len(dataset))
    assert count > 0
    loader = DataLoader(Subset(dataset, range(count)), batch_size=1, num_workers=0,
                        collate_fn=dataset.collate_batch_test, shuffle=False)
    stats = {t:dict(tp=[], fp=[], gt=0, score=[]) for t in [0.3,0.5,0.7]}
    digest = hashlib.sha256()
    completed = 0
    frame_diagnostics = []
    prediction_cache = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            assert batch is not None, f'Invalid frame {index}'
            batch = train_utils.to_device(batch, torch.device('cuda'))
            incremental.begin_frame(index,bisect.bisect_right(dataset.len_record,index))
            if cv_adapter is not None:
                scene = bisect.bisect_right(dataset.len_record,index)
                start = 0 if scene == 0 else dataset.len_record[scene-1]
                cv_adapter.begin_frame(index,scene,index-start,opt.history_delay_frames)
            if logical is not None:
                scene=bisect.bisect_right(dataset.len_record,index)
                start=0 if scene==0 else dataset.len_record[scene-1]
                logical.begin_frame(index,scene,index-start)
            if adapter is not None and opt.save_message_trace:
                scene = bisect.bisect_right(dataset.len_record,index)
                start = 0 if scene == 0 else dataset.len_record[scene-1]
                adapter.context = dict(frame=index,scenario_index=scene,scene_frame=index-start)
            if opt.mode == 'collaborative':
                reference = None
                if opt.verify_incremental_predictions or opt.verify_feature_roundtrip or opt.verify_late_roundtrip or opt.late_cv_mode == 'identity' or (cv_adapter is not None and opt.history_delay_frames == 0) or (logical is not None and np.isinf(opt.logical_rate_mbps)):
                    incremental.enabled=False
                    if adapter is not None:
                        adapter.enabled = False
                    if logical is not None:logical.enabled=False
                    reference = inference_utils.inference_late_fusion(batch, model, dataset)
                    incremental.enabled=True
                    if logical is not None:logical.enabled=True
                    if adapter is not None:
                        adapter.enabled = True
                if opt.disable_late_fusion:
                    batch['ego']['_ego_flag'] = True
                    output = model(batch['ego'])
                    pred,score,gt = dataset.post_process({'ego':batch['ego']},{'ego':output})
                    result = dict(pred_box_tensor=pred,pred_score=score,gt_box_tensor=gt)
                else:
                    result = (cv_adapter.infer(batch, model, dataset) if cv_adapter is not None else
                              late_adapter.infer(batch, model, dataset) if late_adapter is not None
                              else inference_utils.inference_late_fusion(batch, model, dataset))
                if reference is not None:
                    for key in ['pred_box_tensor','pred_score','gt_box_tensor']:
                        a,b = reference[key],result[key]
                        assert (a is None)==(b is None), (index,key)
                        if a is None:
                            continue
                        assert a.shape==b.shape, (index,key,a.shape,b.shape)
                        diff = (a-b).abs().max().item() if a.numel() else 0.0
                        max_difference = max(max_difference,diff)
                        assert torch.allclose(a,b,atol=1e-5,rtol=1e-5), (index,key,diff)
                    verified += 1
            else:
                original = batch['ego']
                ego = dict(original)
                lidar = original['processed_lidar']
                keep = lidar['voxel_coords'][:,0] == 0
                ego['processed_lidar'] = {
                    key:(value[keep] if key in ['voxel_features','voxel_coords','voxel_num_points'] else value)
                    for key,value in lidar.items()}
                ego['record_len'] = torch.ones_like(original['record_len'])
                ego['pairwise_t_matrix'] = original['pairwise_t_matrix'][:,:1,:1]
                ego['_ego_flag'] = True
                output = model(ego)
                # Keep original ego's merged GT and anchors: only input voxels change.
                pred, score, gt = dataset.post_process({'ego':original}, {'ego':output})
                expected_gt = dataset.post_processor.generate_gt_bbx({'ego':original}, project_to_ego=False)
                assert torch.equal(gt, expected_gt), 'GT changed'
                result = dict(pred_box_tensor=pred,pred_score=score,gt_box_tensor=gt)
            gt = result['gt_box_tensor'].detach().cpu().contiguous().numpy()
            digest.update(str((index,gt.shape)).encode())
            digest.update(gt.tobytes())
            offsets = {t:len(stats[t]['tp']) for t in stats}
            for threshold in stats:
                eval_utils.caluclate_tp_fp(result['pred_box_tensor'],result['pred_score'],
                                          result['gt_box_tensor'],stats,threshold)
            if opt.save_frame_diagnostics:
                scene = bisect.bisect_right(dataset.len_record,index)
                start = 0 if scene == 0 else dataset.len_record[scene-1]
                timestamp = dataset.return_timestamp_key(dataset.scenario_database[scene],index-start)
                row = dict(frame=index,scenario_index=scene,timestamp_key=timestamp,
                           gt_count=int(gt.shape[0]))
                for t in stats:
                    label = str(round(t*100))
                    row['tp_'+label] = int(sum(stats[t]['tp'][offsets[t]:]))
                    row['fp_'+label] = int(sum(stats[t]['fp'][offsets[t]:]))
                frame_diagnostics.append(row)
                pred = result['pred_box_tensor']
                score = result['pred_score']
                prediction_cache.append(dict(
                    pred_boxes=np.empty((0,8,3),dtype=np.float32) if pred is None else pred.detach().cpu().numpy().copy(),
                    pred_scores=np.empty((0,),dtype=np.float32) if score is None else score.detach().cpu().numpy().copy(),
                    gt_boxes=gt.copy()))
            completed += 1
            if completed % 100 == 0:
                print(f'Completed {completed}/{count}', flush=True)
    out = Path(opt.output_dir).resolve()
    assert not out.exists() or not any(out.iterdir()), 'Use a new empty run directory'
    out.mkdir(parents=True,exist_ok=True)
    (out/'experiment.json').write_text(json.dumps(dict(schema_version=1,arguments=vars(opt),
        processing_order=['history_observation_selection','pose_estimate_error',
                          'serialized_receiver_demand','sender_latent_dependency_selection','exact_incremental_masked_latent_transport','evaluation'],
        limitations=['No rate limiting, queue, retransmission or wall-clock network.',
                     'Demand masks reliable; feature messages serialized before selection.',
                     'Delay in sampling frames; physical frame interval unconfirmed.']),indent=2),encoding='utf-8')
    ap = eval_utils.eval_final_results(stats,str(out),infer_info=opt.mode)
    if opt.save_frame_diagnostics:
        with (out/'frame_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=list(frame_diagnostics[0]))
            writer.writeheader()
            writer.writerows(frame_diagnostics)
        predictions_dir = out/'predictions'
        predictions_dir.mkdir()
        for index, prediction in enumerate(prediction_cache):
            np.savez_compressed(predictions_dir/f'{index:06d}.npz',**prediction)
    summary = dict(mode=opt.mode,epoch=epoch,model_dir=str(Path(opt.model_dir).resolve()),
                   late_fusion_enabled=opt.mode == 'collaborative' and not opt.disable_late_fusion,
                   frame_diagnostics_saved=opt.save_frame_diagnostics,
                   completed_frames=completed,gt_sha256=digest.hexdigest(),
                   ap30=ap[0],ap50=ap[1],ap70=ap[2],
                   ego_definition='Ego voxels only, same compression/fusion path with one agent; no remote boxes. Original merged GT retained.')
    totals=incremental.totals
    if incremental.delivery_trace is not None:
        incremental.delivery_trace.finish()
        summary['delivery_trace']=dict(**incremental.delivery_trace.metadata,
            sha256=incremental.delivery_trace.sha256,
            messages_used=sum(e.get('delivery_used',False) for e in incremental.events),
            messages_excluded=sum(not e['delivery_used'] for e in incremental.events),
            scope='Timing-only application eligibility replay. Assumes reliable completed/ACKed updates with unchanged encoded versions and sizes. No loss, ACK feedback causality or radio simulation. Remote features gated per scale; demand/pose/confidence/late boxes ideal. Trace timestamps must already include required transport/reassembly effects.')
    if opt.deadline_audit!='off':
        summary['deadline_fusion_audit']=dict(mode=opt.deadline_audit,
            messages_used=sum(e.get('deadline_audit_used',False) for e in incremental.events),
            messages_excluded=sum(e.get('deadline_audit_late',False) for e in incremental.events),
            scope='Synthetic ordinal completion events, not measured timing. Gate applies to per-scale remote features before original fusion; late feature/confidence slots and pairwise transforms removed consistently. All messages still decoded and ACKed into protocol cache. Late detection boxes remain ideal. No rate, queue, radio or deployment deadline claimed.')
        if opt.deadline_audit=='first_late':assert summary['deadline_fusion_audit']['messages_excluded']==1
    if opt.udp_loopback:
        fields=('udp_data_datagrams','udp_data_payload_bytes','udp_ack_datagrams',
                'udp_ack_payload_bytes','udp_ack_suppressed','udp_retransmissions','udp_blocking_wall_s')
        summary['udp_loopback']={k:sum(e.get(k,0) for e in incremental.events) for k in fields}
        summary['udp_loopback']['scope']='Actual localhost UDP for feature messages and ACK only. Blocking until recovery; no deadline, radio or bandwidth model. Demand feedback/pose/confidence/late boxes not sent through sockets. UDP payload counts include fragment headers, exclude UDP/IP/link headers. Suppressed ACK is not transmitted or charged.'
        summary['udp_loopback']['separate_receiver_process']=opt.udp_receiver_process
        if opt.udp_receiver_process:
            summary['udp_loopback']['receiver_pids']=sorted(set(e['udp_receiver_pid'] for e in incremental.events))
            summary['udp_loopback']['scope']+=' Receiver cache/reassembly in spawned process; reconstructed features handed to model process via IPC. Route setup via IPC, not charged. Detector remains in main process.'
        assert summary['udp_loopback']['udp_ack_suppressed']==int(opt.udp_drop_first_ack)
    if opt.audit_drop_first_ack:
        summary.update(ack_loss_audit=dict(
            ack_drops=sum(e.get('audit_ack_drops',0) for e in incremental.events),
            retransmissions=sum(e.get('audit_retransmissions',0) for e in incremental.events),
            scope='One deterministic ACK erasure; synchronous recovery before inference. Synthetic retry clock only, no physical latency/deadline/MTU/radio claim. All data attempts and emitted ACKs charged.'))
        assert summary['ack_loss_audit']['ack_drops']==1
        assert summary['ack_loss_audit']['retransmissions']==1
    assert totals['messages']==totals['bitwise_verified_messages']
    denominator=totals['full_reference_bytes']
    summary.update(incremental_transport=totals,
                   demand_requested_feature_max_abs_difference=incremental.max_requested_difference,
                   demand_required_latent_fraction=totals['required_latent_positions']/totals['all_latent_positions'] if totals['all_latent_positions'] else None,
                   incremental_prediction_verified_frames=verified,
                   incremental_prediction_max_abs_difference=max_difference if verified else None,
                   incremental_data_ratio=totals['data_bytes']/denominator if denominator else None,
                   incremental_total_ratio=totals['total_application_bytes']/denominator if denominator else None,
                   incremental_scope='Receiver point-density demand bitmap serialized and charged as unicast feedback per sender/frame. Reverse bilinear-warp support plus radius-2 decoder halo selects sender-local FP16 latents. Incremental receiver cache reconstructs MASKED latent bits exactly; requested decoded regions verified within 1e-5. Ego/late boxes unchanged. Pose and original confidence/supply metadata still ideal, not charged. Reliable synchronous whole application messages, no MTU/queue/radio. Prototype computes original dense decode then masked re-decode; no compute-speed benefit claimed. Reference is original UNMASKED CI01 full sparse latent messages, no ACK/demand; total includes new demand feedback and ACK/NACK/recovery. Route setup bytes not modeled.')
    with (out/'incremental_messages.jsonl').open('w',encoding='utf8') as f:
        for event in incremental.events:f.write(json.dumps(event)+'\n')
    if opt.save_udp_snapshots:
        assert incremental.snapshots,'No collaborator snapshots captured'
        np.save(out/'udp_sender_snapshots.npy',np.stack(incremental.snapshots),allow_pickle=False)
        (out/'udp_sender_snapshots_metadata.json').write_text(json.dumps(dict(
            key=incremental.snapshot_key,frames=incremental.snapshot_frames,
            shape=list(np.stack(incremental.snapshots).shape),
            scope='Actual demand-selected sender-local FP16 latent snapshots for one directed route and one scale. Sender input only; no AP claim for standalone replay.'),indent=2),encoding='utf8')
    incremental.close()
    if adapter is not None:
        summary.update(roundtrip_verified_frames=verified,
                       roundtrip_max_abs_difference=max_difference,
                       feature_messages=adapter.messages,serialized_feature_bytes=adapter.bytes,
                       packet_loss_probability=opt.packet_loss,comm_seed=opt.comm_seed,
                       packet_stats=adapter.totals,
                       measured_packet_loss_fraction=adapter.totals['packets_lost']/adapter.totals['packets_sent'] if adapter.totals['packets_sent'] else 0,
                       transport_scope=('CF02 packets <=1200 bytes, 32-byte application header. Full collaborator encoder latents BEFORE selection. Independent packet erasure, missing latent positions zero. No delay/retransmission. Shapes assumed known. Demand masks ideal. '
                                        + ('Late messages independently erased; see late_transport_scope. ' if late_adapter is not None else 'Late boxes ideal. ')
                                        + 'Not selected on-air traffic.'))
        assert adapter.messages > 0, 'No collaborator features transported'
        adapter.close()
        if opt.save_message_trace:
            with (out/'feature_messages.jsonl').open('w',encoding='utf-8') as f:
                for event in adapter.trace:
                    f.write(json.dumps(event)+'\n')
            summary['message_trace_records'] = len(adapter.trace)
    if late_adapter is not None:
        summary.update(late_message_loss_probability=opt.late_message_loss,
                       late_messages_sent=late_adapter.sent,late_messages_lost=late_adapter.lost,
                       measured_late_message_loss_fraction=late_adapter.lost/late_adapter.sent if late_adapter.sent else 0,
                       late_transport_scope='Whole in-range non-ego detection message erasure before late postprocessing. Ego and its feature-fusion input retained. No detection-message byte serialization, queue or delay.',
                       late_verified_frames=verified if opt.verify_late_roundtrip else 0,
                       late_verification_max_abs_difference=max_difference if opt.verify_late_roundtrip else None,
                       late_comm_seed=opt.comm_seed)
    if history_dataset is not None:
        summary.update(history_delay_frames=opt.history_delay_frames,
                       history_warmup_frames=sum(x['warmup_ego_only'] for x in history_dataset.audit),
                       history_scope='Current ego; historical collaborators and their historical poses; current merged GT. No noise/loss/queue. Warmup uses ego only. Range gating uses mixed-time poses. Delay in sampling frames, not milliseconds.')
        with (out/'history_audit.jsonl').open('w',encoding='utf-8') as f:
            for row in history_dataset.audit:
                f.write(json.dumps(row)+'\n')
    if pose_dataset is not None:
        summary.update(position_std_m=opt.position_std,yaw_std_deg=opt.yaw_std,pose_seed=opt.pose_seed,
                       pose_error_scope='Independent Gaussian x/y and yaw errors per remote agent per frame; ego exact. Same error reused across feature and late transforms. Point clouds, GT, and range-selected links unchanged. No temporal drift model.')
        with (out/'pose_audit.jsonl').open('w',encoding='utf-8') as f:
            for row in pose_dataset.audit:
                f.write(json.dumps(row)+'\n')
    if cv_adapter is not None:
        summary.update(late_cv_mode=opt.late_cv_mode,cv_match_distance_m=opt.cv_match_distance_m,
                       cv_verified_frames=verified,cv_max_abs_difference=max_difference if verified else None,
                       cv_scope='Late remote boxes only. Two consecutive received observations; world-frame mutual-nearest NMS representatives; nearby pre-NMS candidates inherit XY translation. Original scores/yaw/size and final postprocessing retained. Frame-index time, no GT IDs/velocity, no future observations. Ego/intermediate features unchanged.',
                       cv_messages=len(cv_adapter.audit),
                       cv_matched_representatives=sum(x['matched_representatives'] for x in cv_adapter.audit),
                       cv_shifted_candidates=sum(x['shifted_candidates'] for x in cv_adapter.audit))
        with (out/'late_cv_audit.jsonl').open('w',encoding='utf8') as f:
            for row in cv_adapter.audit:
                f.write(json.dumps(row)+'\n')
    if logical is not None:
        events=logical.events
        summary.update(logical_transport_scope='Receiver-grid decoded FP32 features AFTER warp and supply-demand selection, before MaxFusion. Logical bytes: full FP32 channel vectors + uint32 position +32-byte header. Not compressed sender payload. Shared FIFO, whole-message service, zero propagation/compute delay, scene reset. Late boxes/demand ideal. Late features discarded, no cache.',
                       logical_rate_mbps=opt.logical_rate_mbps if np.isfinite(opt.logical_rate_mbps) else None,
                       logical_unlimited_rate=bool(np.isinf(opt.logical_rate_mbps)),
                       logical_period_ms=opt.logical_period_ms,logical_deadline_ms=opt.logical_deadline_ms,
                       logical_messages=len(events),logical_offered_bytes=sum(e['bytes'] for e in events),
                       logical_on_time_messages=sum(e['status']=='received_on_time' for e in events),
                       logical_verified_frames=verified,logical_verification_max_abs_difference=max_difference if verified else None)
        with (out/'logical_events.jsonl').open('w',encoding='utf-8') as f:
            for event in events:f.write(json.dumps(event)+'\n')
        logical.close()
    (out/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print('BASELINE_EVAL_OK',flush=True)


if __name__ == '__main__':
    main()
