"""Locked-threshold independent test evaluation, no training or validation retuning."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys

from protocol import CASES, MARGIN_PP, SEED, assess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CONTROL = ROOT/'selector_ablation_v1/runs/no_policy_summary_20261202_042926'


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
            raise ValueError('Release/dependency mismatch: '+name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('plan', 'evaluate'), default='plan')
    parser.add_argument('--control-run', type=Path, default=DEFAULT_CONTROL)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--frames', type=int, default=0, help='0 means all eligible test frames; positive limits are smoke only')
    args = parser.parse_args()
    if args.frames < 0:
        parser.error('--frames must be nonnegative')
    manifest = verify()
    if args.task == 'plan':
        print('Split: test; no training; locked cases:', CASES)
        print('AP70 permitted drop:', MARGIN_PP, 'percentage point vs dense conditional; total application bytes must decrease.')
        print('Control run:', args.control_run)
        return
    control_run = args.control_run.resolve()
    control_prov = read(control_run/'provenance.json')
    marker = read(control_run/'ablation_provenance.json')
    summary_result_path = Path(marker['baseline_result'])
    summary_prov_path = summary_result_path.parent/'provenance.json'
    summary_prov = read(summary_prov_path)
    if read(control_run/'ablation_comparison.json')['status'] != 'SELECTOR_ABLATION_COMPLETED' or marker['intervention'] != 'policy_summary_zero_only':
        raise ValueError('Completed spatial-policy ablation required')
    if sha(summary_result_path) != marker['baseline_sha256'] or sha(summary_prov_path) != marker['baseline_provenance_sha256']:
        raise ValueError('Summary validation evidence changed')
    if read(summary_result_path)['status'] != 'SEMANTIC_INCREMENT_EVALUATE_COMPLETED':
        raise ValueError('Corrected summary evaluation required')
    summary_checkpoint = Path(summary_prov['selector'])
    control_checkpoint = control_run/'selector.pth'
    if sha(summary_checkpoint) != summary_prov['selector_sha256']:
        raise ValueError('Summary selector differs from validated checkpoint')
    control_audit = ROOT/'selector_rate_audit_v1/runs/thresholds_20261202_081227'
    audit_prov = read(control_audit/'provenance.json')
    if read(control_audit/'result.json')['status'] != 'SELECTOR_RATE_AUDIT_COMPLETED':
        raise ValueError('Completed control threshold audit required')
    if sha(control_checkpoint) != audit_prov['immutable_inputs_sha256'][str(control_checkpoint)]:
        raise ValueError('Control checkpoint differs from validation threshold audit')
    for key in ('settings', 'codec_config', 'warm_start_sha256', 'backbone_sha256', 'baseline_config_sha256', 'upstream_source_sha256'):
        if control_prov[key] != summary_prov[key]:
            raise ValueError('Training/comparator provenance differs: '+key)
    sys.path.insert(0, str(ROOT/'selector_ablation_v1'))
    import run_control
    if run_control.verify() != marker['release_sha256']:
        raise ValueError('Control release changed')
    sys.path.insert(0, str(ROOT/'semantic_increment_v1'))
    import run_increment as engine
    engine.verify()
    from increment_codec import SemanticIncrementCodec
    from control_codec import SenderOnlyPolicyCodec
    from evaluation_repro import capture_rng, restore_rng, rng_fingerprint, tensor_mapping_hash
    import torch
    phase1 = engine.phase1
    settings = read(ROOT/'semantic_increment_v1/settings.json')
    if settings != summary_prov['settings'] or settings['seed'] != SEED:
        raise ValueError('Training settings changed')
    warm = Path(summary_prov['warm_start'])
    if sha(warm) != summary_prov['warm_start_sha256']:
        raise ValueError('Warm start changed')
    immutable_paths = (summary_checkpoint, control_checkpoint, warm, summary_result_path, summary_prov_path,
                       control_run/'provenance.json', control_run/'result.json', control_run/'ablation_provenance.json',
                       control_audit/'provenance.json', control_audit/'result.json')
    immutable = {str(path): sha(path) for path in immutable_paths}
    dense_state = torch.load(warm, map_location='cpu', weights_only=True)
    config = dense_state['config']
    if config != summary_prov['codec_config'] or config['workers'] != 0 or not torch.cuda.is_available():
        raise RuntimeError('Matching config, workers=0 and server CUDA required')
    args.upstream_root = (HERE.parents[3]/'CoSDH-main').resolve()
    args.model_dir = args.upstream_root/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    if sha(args.model_dir/f"net_epoch{config['checkpoint_epoch']}.pth") != summary_prov['backbone_sha256'] or sha(args.model_dir/'config.yaml') != summary_prov['baseline_config_sha256']:
        raise ValueError('CoSDH checkpoint/config changed')
    sources_before = phase1.source_hashes(args.upstream_root)
    if sources_before != summary_prov['upstream_source_sha256']:
        raise ValueError('CoSDH source differs from training')
    sys.path.insert(0, str(args.upstream_root))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    original_config = load_yaml(str(args.model_dir/'config.yaml'))
    split_paths = {}
    for key in ('root_dir', 'validate_dir', 'test_dir'):
        path = Path(original_config[key])
        split_paths[key] = (path if path.is_absolute() else args.upstream_root/path).resolve()
    if split_paths['test_dir'] in (split_paths['root_dir'], split_paths['validate_dir']):
        raise ValueError('Test dataset path must differ from train and validation')
    phase1.seed(SEED)
    hypes, base, dataset, _ = phase1.build(args, config, train=False, split='test')
    if Path(hypes['validate_dir']).resolve() != split_paths['test_dir']:
        raise ValueError('Dataset was not switched to test')
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    original_codec = engine.PairCodec(config, 'conditional').to(config['device']).eval()
    original_codec.load_state_dict(dense_state['codec'], strict=True)
    # Same deterministic fresh initialization convention as the original standalone evaluator.
    rng = capture_rng()
    codecs = {}
    for name, cls, path in (('summary', SemanticIncrementCodec, summary_checkpoint),
                            ('control', SenderOnlyPolicyCodec, control_checkpoint)):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['settings'] != settings or state['codec_config'] != config or state['warm_start_sha256'] != sha(warm):
            raise ValueError('Selector metadata changed: '+name)
        codec = cls(config, dict(settings))
        codec.load_state_dict(state['codec'], strict=True)
        if any(not torch.equal(codec.state_dict()[key], value) for key, value in dense_state['codec'].items()):
            raise ValueError('Frozen dense codec differs: '+name)
        codec.to(config['device']).eval()
        for parameter in codec.parameters():
            parameter.requires_grad_(False)
        codecs[name] = codec
    wrapper = engine.FrozenCoSDHPair(base, codecs['summary']).to(config['device']).eval()
    frozen = {name: {key: val.detach().cpu().clone() for key, val in codec.state_dict().items()} for name, codec in codecs.items()}
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE/'runs'/('test_'+stamp)).resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/'provenance.json', dict(split='test', dataset_paths={key: str(val) for key, val in split_paths.items()},
        cases=CASES, permitted_ap70_drop_pp=MARGIN_PP, seed=SEED, frames_limit=args.frames,
        release_sha256=manifest, immutable_inputs_sha256=immutable, rng_sha256=rng_fingerprint(rng),
        scope='Locked validation-selected settings on eligible nearest-neighbor test pairs; synchronous ideal transport, exact pose, no remote late boxes. All application feedback/pose/feature/header/index bytes counted. No PHY/MAC/UDP/ACK costs or original-CoSDH byte comparison.'))
    stats = {name: {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)} for name, _, _ in CASES}
    totals = {name: dict(bytes=0, feedback=0, feature=0, selected=0, positions=0) for name in stats}
    used = []
    dense_verified = 0
    gt_hash, input_hash = hashlib.sha256(), hashlib.sha256()
    restore_rng(rng)
    with torch.no_grad(), (out/'frame_results.jsonl').open('w', encoding='utf-8') as log:
        for index, batch in enumerate(phase1.loader(dataset, config, False)):
            if batch is None:
                continue
            if args.frames and len(used) >= args.frames:
                break
            ego = to_device(batch, config['device'])['ego']
            frame_hash = tensor_mapping_hash(ego['processed_lidar'])
            input_hash.update(f'{index}:{frame_hash}'.encode())
            sender, receiver, pose = wrapper.extract(ego)
            gt = dataset.post_processor.generate_gt_bbx({'ego': ego}, project_to_ego=False)
            gt_hash.update(gt.detach().cpu().numpy().tobytes())
            used.append(index)
            record = dict(dataset_index=index, agents=dataset.audit.get(index), processed_lidar_sha256=frame_hash, cases={})
            for name, selection_mode, threshold in CASES:
                codec = codecs['control' if name == 'policy_without_summary' else 'summary']
                codec.selection_mode = selection_mode
                codec.settings['threshold'] = settings['threshold'] if threshold is None else threshold
                fused = codec(sender, receiver, pose)
                if name == 'dense_conditional':
                    expected = original_codec(sender, receiver, pose)
                    if any(not torch.equal(a, b) for a, b in zip(fused, expected)):
                        raise AssertionError('Dense sparse-format output differs from original conditional codec')
                    dense_verified += 1
                predictions = wrapper.detect(fused)
                ledger = codec.last_ledger
                total = totals[name]
                total['bytes'] += ledger['total_application_bytes']
                total['feedback'] += ledger['by_kind']['summary']
                total['feature'] += ledger['by_kind']['feature']
                total['selected'] += sum(s['selected'] for s in ledger['scales'])
                total['positions'] += sum(s['total'] for s in ledger['scales'])
                boxes, scores = dataset.post_processor.post_process({'ego': ego}, {'ego': predictions},
                    confidence_beta=dataset.confidence_beta, confidence_threshold=dataset.confidence_threshold)
                for iou in stats[name]:
                    eval_utils.caluclate_tp_fp(boxes, scores, gt, stats[name], iou)
                record['cases'][name] = ledger
            log.write(json.dumps(record)+'\n')
            if len(used) % 200 == 0:
                print('Test frames:', len(used), flush=True)
    if not used:
        raise RuntimeError('No eligible test pairs')
    rows = {}
    for name, _, threshold in CASES:
        folder = out/name
        folder.mkdir()
        ap = eval_utils.eval_final_results(stats[name], str(folder), infer_info=name)
        total = totals[name]
        rows[name] = dict(frames=len(used), gt_sha256=gt_hash.hexdigest(), threshold=threshold,
            ap30=ap[0], ap50=ap[1], ap70=ap[2], mean_application_bytes=total['bytes']/len(used),
            mean_feedback_bytes=total['feedback']/len(used), mean_serialized_feature_bytes=total['feature']/len(used),
            selected_fraction=total['selected']/total['positions'])
    errors = []
    for name, values in frozen.items():
        if any(not torch.equal(value, codecs[name].state_dict()[key].detach().cpu()) for key, value in values.items()):
            errors.append('weights_changed:'+name)
    if phase1.source_hashes(args.upstream_root) != sources_before:
        errors.append('original_source_changed')
    if any(sha(path) != value for path, value in immutable.items()):
        errors.append('input_artifact_changed')
    if dense_verified != len(used):
        errors.append('dense_not_fully_verified')
    result = dict(status='INTEGRITY_FAILED' if errors else 'SUMMARY_SELECTION_TEST_COMPLETED' if not args.frames else 'SUMMARY_SELECTION_SMOKE_ONLY',
        split='test', results=rows, integrity_errors=errors, sample_indices=used,
        processed_lidar_sha256=input_hash.hexdigest(), dense_bitwise_verified_frames=dense_verified)
    if not errors:
        result['assessment'] = assess(rows, complete=not bool(args.frames))
    save(out/'result.json', result)
    if errors:
        raise AssertionError(str(errors))
    for name, row in rows.items():
        print(f"{name}: frames={row['frames']} AP70={row['ap70']:.6f} bytes={row['mean_application_bytes']:.1f} selected={row['selected_fraction']:.2%}")
    for name, judgment in result['assessment']['vs_dense'].items():
        print(name, 'saving_percent:', judgment['net_application_saving_fraction']*100,
              'AP70_drop_pp:', judgment['ap70_drop_vs_dense_pp'], judgment['status'])
    print('observed_points:', result['assessment']['observed_point_relationship'])
    print(result['status'], out/'result.json', flush=True)


if __name__ == '__main__':
    main()
