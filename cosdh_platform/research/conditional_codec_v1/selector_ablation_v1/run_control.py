"""One extra selector training run; reuse the completed real-summary comparator."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/'semantic_increment_v1'
BASELINE = PREVIOUS/'runs/recovery_20261202_155408/corrected_evaluation/result.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify():
    manifest = read(HERE/'manifest.json')
    for relative, expected in manifest.items():
        if sha(HERE/relative) != expected:
            raise ValueError('Release/dependency differs: '+relative)
    return manifest


def compare(reference, candidate):
    for key in ('sample_indices', 'processed_lidar_sha256'):
        if key not in reference or reference[key] != candidate.get(key):
            raise ValueError('Evaluation input differs: '+key)
    for mode in ('ego', 'dense_conditional', 'semantic_increment'):
        a, b = reference['results'][mode], candidate['results'][mode]
        for key in ('frames', 'gt_sha256'):
            if a[key] != b[key]:
                raise ValueError(mode+' differs: '+key)
        if mode != 'semantic_increment':
            for key in ('ap30', 'ap50', 'ap70', 'mean_application_bytes'):
                if abs(a[key]-b[key]) > 1e-7:
                    raise ValueError(mode+' reference differs: '+key)
    a = reference['results']['semantic_increment']
    b = candidate['results']['semantic_increment']
    if abs(a['mean_feedback_bytes']-b['mean_feedback_bytes']) > 1e-7:
        raise ValueError('Feedback accounting differs')
    return dict(status='SELECTOR_ABLATION_COMPLETED', with_summary=a, policy_without_summary=b,
                ap70_change_pp=100*(b['ap70']-a['ap70']),
                application_bytes_change=b['mean_application_bytes']-a['mean_application_bytes'],
                scope='Only policy summary access ablated. Encoder still conditional; real feedback charged in both. Actual rates may differ; not a rate-matched or zero-feedback baseline. One epoch, one seed, validation split.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['plan', 'run', 'evaluate'], default='plan')
    parser.add_argument('--baseline-result', type=Path, default=BASELINE)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--selector', type=Path)
    args = parser.parse_args()
    manifest = verify()
    if args.task == 'plan':
        print('One new epoch; seed 303; policy sees F_A + zeros; encoder sees F_A + true Q_B.')
        print('Feedback remains transmitted and charged. Existing summary-policy run is reused.')
        print('Baseline:', args.baseline_result)
        return
    if (args.task == 'evaluate') != bool(args.selector):
        parser.error('--selector required only for evaluation-only recovery')
    baseline_path = args.baseline_result.resolve()
    baseline = read(baseline_path)
    provenance_path = baseline_path.parent/'provenance.json'
    provenance = read(provenance_path)
    settings = read(PREVIOUS/'settings.json')
    if baseline['status'] != 'SEMANTIC_INCREMENT_EVALUATE_COMPLETED' or baseline['results']['semantic_increment']['frames'] != 1980:
        raise ValueError('Expected completed 1980-frame corrected reference')
    if provenance['settings'] != settings or settings['epochs'] != 1 or settings['seed'] != 303:
        raise ValueError('Training protocol differs')
    warm = Path(provenance['warm_start'])
    original_reference = HERE.parent/'runs/evaluate_one_epoch_20261201_074550/comparison.json'
    if sha(warm) != provenance['warm_start_sha256'] or sha(original_reference) != provenance['reference_sha256']:
        raise ValueError('Warm start or dense reference differs')
    if args.selector:
        marker = read(args.selector.resolve().parent/'ablation_provenance.json')
        if marker['intervention'] != 'policy_summary_zero_only' or marker['release_sha256'] != manifest:
            raise ValueError('Use a checkpoint produced by this control release')
    out = (args.output_dir or HERE/'runs'/('no_policy_summary_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists():
        raise FileExistsError(out)
    sys.path.insert(0, str(PREVIOUS))
    import run_increment as engine
    from control_codec import SenderOnlyPolicyCodec
    engine.SemanticIncrementCodec = SenderOnlyPolicyCodec
    argv = ['run_increment.py', '--task', args.task, '--warm-start', str(warm),
            '--reference-json', str(original_reference), '--output-dir', str(out)]
    if args.selector:
        argv += ['--selector', str(args.selector.resolve())]
    record = dict(intervention='policy_summary_zero_only', release_sha256=manifest,
                  baseline_result=str(baseline_path), baseline_sha256=sha(baseline_path),
                  baseline_provenance_sha256=sha(provenance_path), settings=settings)
    previous_argv = sys.argv
    try:
        sys.argv = argv
        engine.main()
    finally:
        sys.argv = previous_argv
        if out.exists():
            (out/'ablation_provenance.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    candidate = read(out/'result.json')
    try:
        report = compare(baseline, candidate)
    except Exception as error:
        (out/'ablation_comparison.json').write_text(json.dumps(dict(status='COMPARISON_FAILED', error=str(error)), indent=2), encoding='utf-8')
        raise
    (out/'ablation_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for label in ('with_summary', 'policy_without_summary'):
        row = report[label]
        print(f"{label}: frames={row['frames']} AP70={row['ap70']:.6f} bytes={row['mean_application_bytes']:.1f} selected={row['selected_fraction']:.2%}")
    print('AP70_change_pp:', report['ap70_change_pp'], 'bytes_change:', report['application_bytes_change'])
    print(report['status'], out/'ablation_comparison.json', flush=True)


if __name__ == '__main__':
    main()
