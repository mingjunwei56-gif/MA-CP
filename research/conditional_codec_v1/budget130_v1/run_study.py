"""One additional budget point; reuse the unchanged Phase1 trainer/evaluator."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODES = ('independent', 'decoder_side', 'conditional')
REFERENCE_MODES = ('ego', 'full', 'cosdh_original')
SHAPES = ((96, 352), (48, 176), (24, 88))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def allocation(config):
    result = {}
    for mode in MODES:
        latents = config['conditional_latents'] if mode == 'conditional' else config['independent_latents']
        feature = sum(c * h * w for c, (h, w) in zip(latents, SHAPES))
        summary = 0
        if mode == 'conditional':
            stride = config['summary_stride']
            summary = sum(config['summary_channels'] * ((h + stride - 1) // stride) *
                          ((w + stride - 1) // stride) + 32 for h, w in SHAPES)
        raw = feature + len(SHAPES) * 32 + 96 + summary
        if raw > config['total_application_budget_bytes']:
            raise ValueError('Budget exceeded: ' + mode)
        result[mode] = dict(latent_channels=latents, forward_feature_payload_bytes=feature,
                            feature_header_bytes=96, pose_bytes=96,
                            feedback_including_headers_bytes=summary, nonpadding_bytes=raw,
                            application_padding_bytes=config['total_application_budget_bytes'] - raw,
                            total_application_bytes=config['total_application_budget_bytes'])
    return result


def verify():
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if sha(HERE / name) != expected:
            raise ValueError('Budget release differs: ' + name)
    parent_manifest = json.loads((HERE.parent / 'release_manifest.json').read_text(encoding='utf-8'))
    for name, expected in parent_manifest.items():
        if sha(HERE.parent / name) != expected:
            raise ValueError('Original Phase1 release differs: ' + name)
    config = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
    old = json.loads((HERE.parent / 'one_epoch/config.json').read_text(encoding='utf-8'))
    changed = {k for k in config.keys() | old.keys() if config.get(k) != old.get(k)}
    if changed != {'conditional_latents', 'independent_latents', 'total_application_budget_bytes'}:
        raise ValueError('Only declared budget/latent changes are permitted')
    if config['epochs'] != 1 or config['seed'] != 303:
        raise ValueError('One epoch, one seed protocol differs')
    return config


def compare_results(reference, current):
    for records in (reference, current):
        if set(records) != set(MODES + REFERENCE_MODES):
            raise ValueError('Expected all six comparison groups')
    frames = {record['frames'] for records in (reference, current) for record in records.values()}
    gt = {record['gt_sha256'] for records in (reference, current) for record in records.values()}
    if len(frames) != 1 or len(gt) != 1:
        raise ValueError('Cross-budget samples/GT differ')
    for mode in REFERENCE_MODES:
        if any(abs(reference[mode][key] - current[mode][key]) > 1e-7 for key in ('ap30', 'ap50', 'ap70')):
            raise ValueError('Frozen reference AP changed: ' + mode)
    rows = {}
    high_independent = reference['independent']['ap70']
    for mode in MODES:
        high, low = reference[mode], current[mode]
        if high['mean_application_bytes'] != 250000 or low['mean_application_bytes'] != 130000:
            raise ValueError('Unexpected paid application budget: ' + mode)
        rows[mode] = dict(high_budget_bytes=high['mean_application_bytes'],
                         low_budget_bytes=low['mean_application_bytes'],
                         budget_reduction_fraction=1 - low['mean_application_bytes'] / high['mean_application_bytes'],
                         high_ap50=high['ap50'], low_ap50=low['ap50'],
                         high_ap70=high['ap70'], low_ap70=low['ap70'],
                         ap70_change_pp=100 * (low['ap70'] - high['ap70']),
                         low_ap70_minus_high_independent_pp=100 * (low['ap70'] - high_independent),
                         reaches_high_independent_ap70=low['ap70'] >= high_independent)
    return dict(frames=next(iter(frames)), gt_sha256=next(iter(gt)), results=rows,
                low_budget_conditional_minus_independent_ap70_pp=100 * (current['conditional']['ap70'] - current['independent']['ap70']),
                low_budget_conditional_minus_decoder_side_ap70_pp=100 * (current['conditional']['ap70'] - current['decoder_side']['ap70']),
                scope='Two validation budget points, one seed and one epoch. Total application bytes include padding/feedback/pose. No optimal rate-distortion curve, statistical significance, or radio-resource claim.')


def run_step(command, log_path, name):
    print('Running:', name, 'full_log:', log_path, flush=True)
    with log_path.open('w', encoding='utf-8') as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f'{name} failed (exit={completed.returncode}); evidence retained in {log_path}')
    print('Completed:', name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['plan', 'run', 'evaluate'], default='plan')
    parser.add_argument('--upstream-root', type=Path, default=HERE.parents[3] / 'CoSDH-main')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--trained-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--reference-json', type=Path,
                        default=HERE.parent / 'runs/evaluate_one_epoch_20261201_074550/comparison.json')
    args = parser.parse_args()
    config = verify()
    cost = allocation(config)
    if args.task == 'plan':
        print(json.dumps(dict(epochs_per_method=config['epochs'], seed=config['seed'],
                              changed_settings='Budget and latent channels only; original source unchanged', allocation=cost), indent=2))
        return
    if args.task == 'run' and args.trained_dir:
        parser.error('--trained-dir is for evaluate only; run trains new codecs from scratch')
    if args.task == 'evaluate' and not args.trained_dir:
        parser.error('evaluate requires --trained-dir')
    reference_path = args.reference_json.resolve()
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    if any(reference[mode]['mean_application_bytes'] != 250000 for mode in MODES):
        raise ValueError('Expected existing 250000-byte comparison')
    if args.task == 'evaluate':
        state_path = args.trained_dir.resolve() / 'provenance.json'
        if json.loads(state_path.read_text(encoding='utf-8'))['config'] != config:
            raise ValueError('Training config differs from the released 130000-byte config')
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE / 'runs' / f'study_{timestamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    commands = [sys.executable, '-u', str(HERE.parent / 'run.py'),
                '--config', str(HERE / 'config.json'), '--upstream-root', str(args.upstream_root.resolve())]
    if args.model_dir:
        commands += ['--model-dir', str(args.model_dir.resolve())]
    trained = args.trained_dir.resolve() if args.trained_dir else out / 'train'
    provenance = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                      config=config, allocation=cost, reference_sha256=sha(reference_path),
                      release=json.loads((HERE / 'manifest.json').read_text(encoding='utf-8')),
                      timestamp_timezone='Asia/Shanghai', trained_dir=str(trained),
                      status='STARTED_NOT_COMPLETED')
    (out / 'study_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    if args.task == 'run':
        run_step(commands + ['--task', 'train', '--output-dir', str(trained)], out / 'train.log', 'three codecs, one epoch each')
    evaluated = out / 'evaluate'
    run_step(commands + ['--task', 'evaluate', '--trained-dir', str(trained), '--split', 'validate',
                          '--output-dir', str(evaluated)], out / 'evaluate.log', 'full validation')
    current = json.loads((evaluated / 'comparison.json').read_text(encoding='utf-8'))
    comparison = compare_results(reference, current)
    comparison['allocation_from_released_shapes'] = cost
    comparison['reference_sha256'] = sha(reference_path)
    comparison['current_comparison_sha256'] = sha(evaluated / 'comparison.json')
    comparison['status'] = 'BUDGET130_TRAIN_VALIDATE_COMPLETED'
    (out / 'budget_comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
    for mode, record in comparison['results'].items():
        print(f"{mode}: frames={comparison['frames']} bytes=130000 AP50={record['low_ap50']:.6f} AP70={record['low_ap70']:.6f} change_vs_own_250k_pp={record['ap70_change_pp']:+.4f}", flush=True)
    print('BUDGET130_TRAIN_VALIDATE_COMPLETED', out, flush=True)


if __name__ == '__main__':
    main()
