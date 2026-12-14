"""Evaluate four thresholds in one dataset traversal. No training or checkpoint writes."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

from audit_logic import THRESHOLDS, reference_errors, rate_comparison

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTROL = ROOT/'selector_ablation_v1'
DEFAULT_RUN = CONTROL/'runs/no_policy_summary_20261202_042926'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def verify():
    manifest = read(HERE/'manifest.json')
    for name, expected in manifest.items():
        if sha(HERE/name) != expected:
            raise ValueError('Release/dependency changed: '+name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('plan', 'evaluate'), default='plan')
    parser.add_argument('--control-run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    manifest = verify()
    if args.task == 'plan':
        print('Thresholds:', THRESHOLDS, '; frozen no-policy-summary checkpoint; zero training epochs.')
        print('One shared feature extraction per frame; 0.50 must reproduce the completed control.')
        print('Reference run:', args.control_run)
        return
    run = args.control_run.resolve()
    reference = read(run/'result.json')
    provenance = read(run/'provenance.json')
    marker = read(run/'ablation_provenance.json')
    if reference['status'] != 'SEMANTIC_INCREMENT_TRAIN_VALIDATE_COMPLETED':
        raise ValueError('Expected completed trained control run')
    if marker['intervention'] != 'policy_summary_zero_only':
        raise ValueError('Wrong selector intervention')
    if read(run/'ablation_comparison.json')['status'] != 'SELECTOR_ABLATION_COMPLETED':
        raise ValueError('Original ablation comparison not completed')
    summary_path = Path(marker['baseline_result'])
    summary = read(summary_path)
    if sha(summary_path) != marker['baseline_sha256']:
        raise ValueError('Summary comparator changed')
    for key in ('sample_indices', 'processed_lidar_sha256'):
        if reference[key] != summary[key]:
            raise ValueError('Comparators differ: '+key)
    if reference['results']['semantic_increment']['frames'] != 1980:
        raise ValueError('Expected full 1980-frame validation')
    sys.path.insert(0, str(CONTROL))
    import run_control
    if run_control.verify() != marker['release_sha256']:
        raise ValueError('Trained control release differs')
    sys.path.insert(0, str(ROOT/'semantic_increment_v1'))
    import run_increment as engine
    engine.verify()
    from control_codec import SenderOnlyPolicyCodec
    from evaluation_repro import prepare_reference_validation, restore_rng, tensor_mapping_hash, rng_fingerprint
    import torch
    phase1 = engine.phase1
    settings = read(ROOT/'semantic_increment_v1/settings.json')
    if settings != provenance['settings'] or settings['threshold'] != 0.5:
        raise ValueError('Original threshold/training settings differ')
    checkpoint = run/'selector.pth'
    warm = Path(provenance['warm_start'])
    immutable = {str(path): sha(path) for path in (checkpoint, warm, run/'result.json', summary_path)}
    if sha(warm) != provenance['warm_start_sha256']:
        raise ValueError('Warm start differs')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    dense_state = torch.load(warm, map_location='cpu', weights_only=True)
    config = state['codec_config']
    if state['settings'] != settings or config != dense_state['config'] or state['warm_start_sha256'] != sha(warm):
        raise ValueError('Checkpoint provenance differs')
    if not torch.cuda.is_available() or config['workers'] != 0:
        raise RuntimeError('Run evaluation on server CUDA with workers=0')
    args.upstream_root = (HERE.parents[3]/'CoSDH-main').resolve()
    args.model_dir = args.upstream_root/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    backbone = args.model_dir/f"net_epoch{config['checkpoint_epoch']}.pth"
    if sha(backbone) != provenance['backbone_sha256'] or sha(args.model_dir/'config.yaml') != provenance['baseline_config_sha256']:
        raise ValueError('Perception checkpoint/config differs')
    source_before = phase1.source_hashes(args.upstream_root)
    if source_before != provenance['upstream_source_sha256']:
        raise ValueError('Perception source differs from completed control')
    phase1.seed(settings['seed'])
    _, base, _, _ = phase1.build(args, config, train=False, split='validate')
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    codec = SenderOnlyPolicyCodec(config, dict(settings))
    codec.load_state_dict(state['codec'], strict=True)
    if any(not torch.equal(codec.state_dict()[key], value) for key, value in dense_state['codec'].items()):
        raise ValueError('Frozen conditional codec changed')
    wrapper = engine.FrozenCoSDHPair(base, codec).to(config['device']).eval()
    for parameter in wrapper.parameters():
        parameter.requires_grad_(False)
    dataset, original, rng = prepare_reference_validation(phase1, args, config, dense_state, engine.PairCodec, wrapper.perception)
    del original
    frozen_before = {key: value.detach().cpu().clone() for key, value in codec.state_dict().items()}
    out = (args.output_dir or HERE/'runs'/('thresholds_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/'provenance.json', dict(release_sha256=manifest, immutable_inputs_sha256=immutable,
        reference_run=str(run), thresholds=THRESHOLDS, settings=settings,
        rng_sha256=rng_fingerprint(rng), training=False,
        scope='Only inference threshold changes; policy ignores summary, encoder retains real summary; feedback charged. Validation-only rate comparison.'))
    stats = {t: {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)} for t in THRESHOLDS}
    totals = {t: dict(bytes=0, feedback=0, feature=0, selected=0, positions=0) for t in THRESHOLDS}
    used = []
    gt_hash, input_hash = hashlib.sha256(), hashlib.sha256()
    restore_rng(rng)
    with torch.no_grad(), (out/'frame_results.jsonl').open('w', encoding='utf-8') as log:
        for index, batch in enumerate(phase1.loader(dataset, config, False)):
            if batch is None:
                continue
            ego = to_device(batch, config['device'])['ego']
            frame_hash = tensor_mapping_hash(ego['processed_lidar'])
            input_hash.update(f'{index}:{frame_hash}'.encode())
            gt = dataset.post_processor.generate_gt_bbx({'ego': ego}, project_to_ego=False)
            gt_hash.update(gt.detach().cpu().numpy().tobytes())
            sender, receiver, pose = wrapper.extract(ego)
            used.append(index)
            record = dict(dataset_index=index, processed_lidar_sha256=frame_hash, thresholds={})
            for threshold in THRESHOLDS:
                codec.settings['threshold'] = threshold
                codec.selection_mode = 'learned'
                predictions = wrapper.detect(codec(sender, receiver, pose))
                ledger = codec.last_ledger
                total = totals[threshold]
                total['bytes'] += ledger['total_application_bytes']
                total['feedback'] += ledger['by_kind']['summary']
                total['feature'] += ledger['by_kind']['feature']
                total['selected'] += sum(s['selected'] for s in ledger['scales'])
                total['positions'] += sum(s['total'] for s in ledger['scales'])
                boxes, scores = dataset.post_processor.post_process({'ego': ego}, {'ego': predictions},
                    confidence_beta=dataset.confidence_beta, confidence_threshold=dataset.confidence_threshold)
                for iou in stats[threshold]:
                    eval_utils.caluclate_tp_fp(boxes, scores, gt, stats[threshold], iou)
                record['thresholds'][str(threshold)] = ledger
            log.write(json.dumps(record)+'\n')
            if len(used) % 200 == 0:
                print('Evaluated frames:', len(used), flush=True)
    if not used:
        raise RuntimeError('No eligible frames')
    rows = []
    for threshold in THRESHOLDS:
        folder = out/f'threshold_{threshold:.2f}'
        folder.mkdir()
        ap = eval_utils.eval_final_results(stats[threshold], str(folder), infer_info='threshold')
        total = totals[threshold]
        rows.append(dict(threshold=threshold, frames=len(used), gt_sha256=gt_hash.hexdigest(),
            ap30=ap[0], ap50=ap[1], ap70=ap[2], mean_application_bytes=total['bytes']/len(used),
            mean_feedback_bytes=total['feedback']/len(used), mean_serialized_feature_bytes=total['feature']/len(used),
            selected_fraction=total['selected']/total['positions']))
    errors = reference_errors(reference, used, input_hash.hexdigest(), rows)
    if any(not torch.equal(codec.state_dict()[key].detach().cpu(), value) for key, value in frozen_before.items()):
        errors.append('codec_weights_changed')
    if phase1.source_hashes(args.upstream_root) != source_before:
        errors.append('original_source_changed')
    if any(sha(path) != expected for path, expected in immutable.items()):
        errors.append('input_artifact_changed')
    report = dict(status='REFERENCE_FAILED' if errors else 'SELECTOR_RATE_AUDIT_COMPLETED',
                  reference_errors=errors, sample_indices=used, processed_lidar_sha256=input_hash.hexdigest(), rows=rows)
    # Preserve results even when identity checks fail; never label those as a fair comparison.
    if not errors:
        report['comparison'] = rate_comparison(summary['results']['semantic_increment'], rows)
    save(out/'result.json', report)
    if errors:
        raise AssertionError(f'Reference checks failed: {errors}; evidence: {out}')
    for row in rows:
        print(f"threshold={row['threshold']:.2f} AP70={row['ap70']:.6f} bytes={row['mean_application_bytes']:.1f} selected={row['selected_fraction']:.2%}")
    comparison = report['comparison']
    print('reference_0.50: MATCHED; frames:', len(used))
    print('nearest_threshold:', comparison['nearest_without_policy_summary']['threshold'], 'rate_status:', comparison['rate_status'],
          'byte_difference_percent:', comparison['relative_byte_difference']*100, 'AP70_change_pp:', comparison['ap70_change_pp'])
    print(report['status'], out/'result.json', flush=True)


if __name__ == '__main__':
    main()
