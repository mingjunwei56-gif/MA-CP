"""Frozen separate0.50 codec: controlled spatial error of receiver summary only."""
import argparse
import copy
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

from release import HERE, read, save, sha, verify

ROOT = HERE.parent
JOINT = ROOT/'joint_sender_v1'


def check_zero_reference(prior, row, indices, input_hash, partial):
    errors = []
    if indices != prior['sample_indices'][:len(indices)]:
        errors.append('eligible_indices')
    if partial:
        return errors
    if indices != prior['sample_indices'] or input_hash != prior['processed_lidar_sha256']:
        errors.append('full_inputs')
    expected = prior['results']['separate_0.50']
    for key in ('frames', 'gt_sha256'):
        if row[key] != expected[key]:
            errors.append('zero:'+key)
    for key in ('ap30', 'ap50', 'ap70', 'mean_application_bytes', 'mean_feedback_bytes', 'selected_fraction'):
        if not math.isfinite(row[key]) or abs(row[key]-expected[key]) > 1e-7:
            errors.append('zero:'+key)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('plan', 'smoke', 'evaluate'), default='plan')
    parser.add_argument('--run-dir', type=Path, default=JOINT/'runs/run_20261205_002134')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    manifest = verify()
    experiment = read(HERE/'settings.json')
    if args.task == 'plan':
        print('Frozen separate0.50; validation only; no training. Cases:', experiment['cases'])
        print('Only decoded summary alignment changes. Full evaluation must reproduce prior separate0.50.')
        return
    run = args.run_dir.resolve()
    prior = read(run/'result.json')
    provenance = read(run/'provenance.json')
    if prior['status'] != 'JOINT_SENDER_VALIDATION_COMPLETED':
        raise ValueError('Completed full joint validation required')
    if read(run/'training_comparison.json')['status'] != 'MATCHED_INITIALIZATION_AND_TRAINING_INPUTS':
        raise ValueError('Joint training input verification missing')
    sys.path.insert(0, str(JOINT))
    import run_joint
    if run_joint.verify() != provenance['release_sha256']:
        raise ValueError('Trained joint release differs')
    sys.path.insert(0, str(ROOT/'semantic_increment_v1'))
    import run_increment as engine
    engine.verify()
    from error_codec import SummaryErrorCodec
    from spatial_error import draw_error, mask_difference
    from evaluation_repro import prepare_reference_validation, restore_rng, rng_fingerprint, tensor_mapping_hash
    import torch
    phase1 = engine.phase1
    settings = read(JOINT/'settings.json')
    if settings != provenance['settings'] or settings['seed'] != experiment['seed'] or settings['threshold'] != experiment['threshold']:
        raise ValueError('Trained settings differ')
    warm = ROOT/'runs/train_one_epoch_20261201_000105/conditional/best.pth'
    for path, expected in provenance['immutable_inputs_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Original training input changed: '+path)
    if str(warm) not in provenance['immutable_inputs_sha256']:
        raise ValueError('Unexpected warm-start path')
    checkpoint = run/'separate/joint.pth'
    if sha(checkpoint) != read(run/'evaluation_checkpoints.json')[str(checkpoint)]:
        raise ValueError('Trained checkpoint differs')
    immutable_paths = [warm, checkpoint, run/'result.json', run/'provenance.json',
                       run/'evaluation_checkpoints.json', run/'training_comparison.json']
    immutable = {str(path): sha(path) for path in immutable_paths}
    immutable.update(provenance['immutable_inputs_sha256'])
    config = provenance['codec_config']
    if config['workers'] != 0 or not torch.cuda.is_available():
        raise RuntimeError('Server CUDA, workers=0 required; local tests do not evaluate AP')
    dense_state = torch.load(warm, map_location='cpu', weights_only=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if dense_state['config'] != config or state['architecture'] != 'separate' or state['settings'] != settings or state['codec_config'] != config or state['warm_start_sha256'] != sha(warm):
        raise ValueError('Checkpoint metadata differs')
    args.upstream_root = (HERE.parents[3]/'CoSDH-main').resolve()
    args.model_dir = args.upstream_root/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    backbone = args.model_dir/f"net_epoch{config['checkpoint_epoch']}.pth"
    if sha(backbone) != provenance['backbone_sha256']:
        raise ValueError('Frozen backbone changed')
    immutable[str(backbone)] = sha(backbone)
    sources = phase1.source_hashes(args.upstream_root)
    if sources != provenance['original_source_sha256']:
        raise ValueError('Original perception sources changed')
    phase1.seed(settings['seed'])
    hypes, base, _, _ = phase1.build(args, config, train=False, split='validate')
    lidar_range = hypes['preprocess']['cav_lidar_range']
    bounds = [float(lidar_range[i]) for i in (0, 1, 3, 4)]
    codec = SummaryErrorCodec(config, settings, bounds).to(config['device']).eval()
    codec.load_state_dict(state['codec'], strict=True)
    for parameter in codec.parameters():
        parameter.requires_grad_(False)
    wrapper = engine.FrozenCoSDHPair(base, codec).to(config['device']).eval()
    dataset, original, rng = prepare_reference_validation(phase1, args, config, dense_state, engine.PairCodec, wrapper.perception)
    del original
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    frozen_codec = tensor_mapping_hash(codec.state_dict())
    frozen_backbone = tensor_mapping_hash(base.state_dict())
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE/'runs'/f'{args.task}_{stamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/'provenance.json', dict(schema=experiment['schema'], experiment=experiment, source_run=str(run),
        split='validate', training=False, frame_limit=10 if args.task == 'smoke' else None,
        release_sha256=manifest, immutable_inputs_sha256=immutable,
        lidar_bounds_xy=bounds, rng_sha256=rng_fingerprint(rng), original_source_sha256=sources,
        error_scope='Sender-consumed decoded summary only. Shared error across summary scales and both sender heads. Actual decoder context/current sender feature/GT unchanged.',
        sampling='No physical time model. Error draws keyed by seed and eligible dataset index; dataset RNG untouched.',
        accounting='Original summary and pose bytes charged; alignment is sender-local compute. Actual selected SPI1 payloads, bitmap and headers. No ACK/radio overhead.'))
    cases = experiment['cases']
    if cases[0] != dict(name='zero', xy_std_m=0., yaw_std_deg=0.):
        raise ValueError('Zero baseline must be first')
    stats = {case['name']: {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)} for case in cases}
    totals = {name: dict(bytes=0, feedback=0, selected=0, positions=0, mask_flipped=0, mask_intersection=0,
        mask_union=0, mask_cells=0, summary_changed=0, summary_values=0, summary_abs_diff=0.,
        summary_outside=0, summary_cells=0, coverage_deficit=0., abs_xy_error=0., abs_yaw_error=0.) for name in stats}
    indices = []
    gt_hash, input_hash = hashlib.sha256(), hashlib.sha256()
    identity_frames, identity_max = 0, 0.
    restore_rng(rng)
    with torch.no_grad(), (out/'frames.jsonl').open('w', encoding='utf-8') as log:
        for index, batch in enumerate(phase1.loader(dataset, config, False)):
            if batch is None:
                continue
            if args.task == 'smoke' and len(indices) >= 10:
                break
            ego = to_device(batch, config['device'])['ego']
            signature = tensor_mapping_hash(ego['processed_lidar'])
            input_hash.update(f'{index}:{signature}'.encode())
            sender, receiver, pose = wrapper.extract(ego)
            # Pooling with a partial final bin would not span uniform cells.
            if any(any(d % config['summary_stride'] for d in value.shape[-2:]) for value in receiver):
                raise ValueError('Summary geometry requires exact uniform pooling bins')
            feature_signature = tensor_mapping_hash({**{f'sender{i}': x for i, x in enumerate(sender)},
                **{f'receiver{i}': x for i, x in enumerate(receiver)}, 'pose': pose})
            gt = dataset.post_processor.generate_gt_bbx({'ego': ego}, project_to_ego=False)
            gt_hash.update(gt.detach().cpu().numpy().tobytes())
            indices.append(index)
            # Unmodified forward of the SAME checkpoint is the bitwise anchor.
            codec.intervention_enabled = False
            clean_fused = codec(sender, receiver, pose)
            clean_ledger = copy.deepcopy(codec.last_ledger)
            clean_predictions = wrapper.detect(clean_fused)
            clean_masks = [mask.detach().clone() for mask in codec.last_masks]
            codec.intervention_enabled = True
            record = dict(dataset_index=index, processed_lidar_sha256=signature, cases={})
            for case in cases:
                name = case['name']
                codec.error = draw_error(experiment['seed'], index, case['xy_std_m'], case['yaw_std_deg'])
                fused = codec(sender, receiver, pose)
                ledger = copy.deepcopy(codec.last_ledger)
                predictions = wrapper.detect(fused)
                if name == 'zero':
                    differences = [float((a-b).abs().max()) for a, b in zip(fused, clean_fused)]
                    differences += [float((predictions[key]-clean_predictions[key]).abs().max()) for key in clean_predictions]
                    current_max = max(differences)
                    identity_max = max(identity_max, current_max)
                    if current_max != 0. or ledger != clean_ledger or any(not torch.equal(a, b) for a, b in zip(codec.last_masks, clean_masks)):
                        save(out/'identity_failure.json', dict(dataset_index=index, max_abs_difference=current_max))
                        raise AssertionError('Zero-error intervention differs from unmodified checkpoint')
                    identity_frames += 1
                masks = mask_difference(clean_masks, codec.last_masks)
                total = totals[name]
                total['bytes'] += ledger['total_application_bytes']
                total['feedback'] += ledger['by_kind']['summary']
                total['selected'] += sum(scale['selected'] for scale in ledger['scales'])
                total['positions'] += sum(scale['total'] for scale in ledger['scales'])
                for key in ('flipped', 'intersection', 'union', 'cells'):
                    total['mask_'+key] += masks[key]
                for audit in codec.summary_audit:
                    for destination, source in (('summary_changed', 'changed_values'), ('summary_values', 'values'),
                        ('summary_abs_diff', 'abs_difference_sum'), ('summary_outside', 'out_of_bounds_cells'),
                        ('summary_cells', 'cells'), ('coverage_deficit', 'coverage_deficit_sum')):
                        total[destination] += audit[source]
                total['abs_xy_error'] += math.hypot(codec.error['dx_m'], codec.error['dy_m'])
                total['abs_yaw_error'] += abs(codec.error['yaw_deg'])
                boxes, scores = dataset.post_processor.post_process({'ego': ego}, {'ego': predictions},
                    confidence_beta=dataset.confidence_beta, confidence_threshold=dataset.confidence_threshold)
                for iou in stats[name]:
                    eval_utils.caluclate_tp_fp(boxes, scores, gt, stats[name], iou)
                record['cases'][name] = dict(error=dict(codec.error), ledger=ledger,
                    masks_vs_zero=masks, summary_by_scale=copy.deepcopy(codec.summary_audit))
            after = tensor_mapping_hash({**{f'sender{i}': x for i, x in enumerate(sender)},
                **{f'receiver{i}': x for i, x in enumerate(receiver)}, 'pose': pose})
            if after != feature_signature:
                raise AssertionError('Current features/pose modified by summary intervention')
            log.write(json.dumps(record, allow_nan=False)+'\n')
            if len(indices) % 200 == 0:
                print('Summary spatial error frames:', len(indices), flush=True)
    if not indices:
        raise RuntimeError('No eligible validation frames')
    rows = {}
    for case in cases:
        name = case['name']
        folder = out/name
        folder.mkdir()
        ap = eval_utils.eval_final_results(stats[name], str(folder), infer_info=name)
        total = totals[name]
        rows[name] = dict(**case, frames=len(indices), gt_sha256=gt_hash.hexdigest(), ap30=ap[0], ap50=ap[1], ap70=ap[2],
            mean_application_bytes=total['bytes']/len(indices), mean_feedback_bytes=total['feedback']/len(indices),
            selected_fraction=total['selected']/total['positions'], mask_flip_fraction=total['mask_flipped']/total['mask_cells'],
            mask_jaccard_vs_zero=total['mask_intersection']/total['mask_union'] if total['mask_union'] else 1.,
            summary_mean_abs_difference=total['summary_abs_diff']/total['summary_values'],
            summary_changed_fraction=total['summary_changed']/total['summary_values'],
            summary_out_of_bounds_fraction=total['summary_outside']/total['summary_cells'],
            summary_mean_coverage_deficit=total['coverage_deficit']/total['summary_cells'],
            mean_realized_xy_norm_m=total['abs_xy_error']/len(indices), mean_realized_abs_yaw_deg=total['abs_yaw_error']/len(indices))
    zero = rows['zero']
    for row in rows.values():
        row['ap70_change_vs_zero_pp'] = 100*(row['ap70']-zero['ap70'])
        row['application_bytes_change_vs_zero_fraction'] = row['mean_application_bytes']/zero['mean_application_bytes']-1
    errors = check_zero_reference(prior, zero, indices, input_hash.hexdigest(), args.task == 'smoke')
    if tensor_mapping_hash(codec.state_dict()) != frozen_codec or tensor_mapping_hash(base.state_dict()) != frozen_backbone:
        errors.append('frozen_weights_or_buffers_changed')
    if phase1.source_hashes(args.upstream_root) != sources or any(sha(path) != expected for path, expected in immutable.items()):
        errors.append('source_or_inputs_changed')
    verify()
    report = dict(status='SUMMARY_SPATIAL_REFERENCE_FAILED' if errors else 'SUMMARY_SPATIAL_'+args.task.upper()+'_COMPLETED',
        results=rows, identity_verified_frames=identity_frames, identity_max_abs_difference=identity_max,
        zero_reference='PARTIAL_IDENTITY_AND_SAMPLE_PREFIX_ONLY' if args.task == 'smoke' else 'MATCHED' if not errors else 'FAILED',
        reference_errors=errors, sample_indices=indices, processed_lidar_sha256=input_hash.hexdigest(),
        scope='Frozen separate0.50, validation controlled summary alignment error only. Common Gaussian draws seed303. Both sender encoder and selector affected; not their separate causal contributions. Coarse-summary resampling and boundary fill are included and audited. No new 2pp pass/fail rule applied relative to degraded zero baseline.')
    save(out/'result.json', report)
    for name, row in rows.items():
        print(f"{name}: AP70={row['ap70']:.6f} change_pp={row['ap70_change_vs_zero_pp']:.6f} bytes={row['mean_application_bytes']:.1f} selected={row['selected_fraction']:.2%} mask_flip={row['mask_flip_fraction']:.2%}")
    print('zero_identity:', identity_frames, identity_max, 'prior_reference:', report['zero_reference'])
    print(report['status'], out/'result.json', flush=True)
    if errors:
        raise AssertionError(str(errors))


if __name__ == '__main__':
    main()
