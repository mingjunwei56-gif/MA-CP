"""Preserve failed-run evidence and reevaluate its saved selector, without training."""
import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODES = ('ego', 'dense_conditional', 'semantic_increment')


def saved_ap(path):
    text = path.read_text(encoding='utf-8')
    mapping = {'ap30': 'ap30', 'ap_50': 'ap50', 'ap_70': 'ap70'}
    values = {}
    for yaml_key, result_key in mapping.items():
        match = re.search(r'^' + yaml_key + r':\s*([-+0-9.eE]+)\s*$', text, flags=re.MULTILINE)
        if not match:
            raise ValueError(f'Cannot read {yaml_key} from {path}')
        values[result_key] = float(match.group(1))
    return values


def recover_metrics(directory):
    counts = {m: dict(bytes=0, feedback=0, feature=0, selected=0, positions=0, loss=0., negative=0) for m in MODES}
    frames = 0
    with (directory/'frame_results.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row['variants']) != set(MODES):
                raise ValueError('Incomplete frame evidence')
            frames += 1
            for mode, item in row['variants'].items():
                ledger = item['ledger']
                total = counts[mode]
                total['bytes'] += ledger['total_application_bytes']
                total['feedback'] += ledger['by_kind'].get('summary', 0)
                total['feature'] += ledger['by_kind'].get('feature', 0)
                total['selected'] += sum(v['selected'] for v in ledger['scales'])
                total['positions'] += sum(v['total'] for v in ledger['scales'])
                total['loss'] += item['detection_loss']
                total['negative'] += int(item['incremental_task_utility'] < 0)
    if not frames:
        raise ValueError('Empty frame evidence')
    result = {}
    for mode in MODES:
        totals = counts[mode]
        result[mode] = dict(frames=frames, **saved_ap(directory/mode/f'eval_{mode}.yaml'),
            mean_application_bytes=totals['bytes']/frames, mean_feedback_bytes=totals['feedback']/frames,
            mean_serialized_feature_bytes=totals['feature']/frames,
            selected_fraction=totals['selected']/totals['positions'] if totals['positions'] else 0.,
            mean_detection_loss=totals['loss']/frames, negative_task_utility_fraction=totals['negative']/frames)
    return result


def choose_run(explicit=None):
    if explicit:
        selected = explicit.resolve()
    else:
        candidates = []
        for directory in (HERE/'runs').glob('run_*'):
            if not (directory/'selector.pth').is_file() or not (directory/'training.json').is_file():
                continue
            result_path = directory/'result.json'
            if result_path.exists() and json.loads(result_path.read_text(encoding='utf-8')).get('status') != 'EVALUATION_REFERENCE_FAILED':
                continue
            if not (directory/'frame_results.jsonl').is_file() or any(not (directory/m/f'eval_{m}.yaml').is_file() for m in MODES):
                continue
            candidates.append(directory)
        if not candidates:
            raise FileNotFoundError('No failed complete evaluation found. Specify --run-dir with the directory containing selector.pth.')
        selected = max(candidates, key=lambda p: (p/'selector.pth').stat().st_mtime).resolve()
    if not (selected/'selector.pth').is_file():
        raise FileNotFoundError(selected/'selector.pth')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--inspect-only', action='store_true')
    parser.add_argument('--reference-json', type=Path, default=HERE.parent/'runs/evaluate_one_epoch_20261201_074550/comparison.json')
    args = parser.parse_args()
    from run_increment import verify
    import run as phase1
    verify()
    directory = choose_run(args.run_dir)
    result = recover_metrics(directory)
    reference = json.loads(args.reference_json.read_text(encoding='utf-8'))['conditional']
    differences = {key: result['dense_conditional'][key]-reference[key] for key in ('ap30', 'ap50', 'ap70')}
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    evidence = HERE/'runs'/f'recovery_{timestamp}'
    evidence.mkdir(parents=True, exist_ok=False)
    paths = [directory/'frame_results.jsonl', directory/'selector.pth', directory/'provenance.json',
             directory/'training.json', *[directory/m/f'eval_{m}.yaml' for m in MODES]]
    report = dict(status='RECOVERED_UNVERIFIED_OLD_EVALUATION', source_run=str(directory),
        evidence_sha256={str(p): phase1.sha(p) for p in paths}, results=result,
        dense_reference_ap_difference=differences,
        gt_sha256=None, gt_note='Old failed run did not persist GT hash; do not substitute the reference hash.',
        net_application_saving_fraction=1-result['semantic_increment']['mean_application_bytes']/result['dense_conditional']['mean_application_bytes'],
        scope='Recovered from old saved YAML and per-frame accounting. Reference mismatch remains; reevaluation required. Does not mark old evidence as passed.')
    (evidence/'old_run_recovered.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Selected existing trained selector:', directory/'selector.pth', flush=True)
    print('Old dense reference AP differences:', differences, flush=True)
    for mode, row in result.items():
        print(f"old_unverified {mode}: frames={row['frames']} AP70={row['ap70']:.9f} bytes={row['mean_application_bytes']:.1f}", flush=True)
    print('Old evidence retained:', evidence/'old_run_recovered.json', flush=True)
    if args.inspect_only:
        return
    # Explicit --task evaluate cannot enter the trainer. The old directory and
    # old checkpoint remain read-only inputs; corrected evidence uses a new path.
    provenance = json.loads((directory/'provenance.json').read_text(encoding='utf-8'))
    command = [sys.executable, '-u', str(HERE/'run_increment.py'), '--task', 'evaluate',
               '--selector', str(directory/'selector.pth'), '--warm-start', provenance['warm_start'],
               '--reference-json', str(args.reference_json.resolve()), '--output-dir', str(evidence/'corrected_evaluation')]
    (evidence/'reevaluation_command.json').write_text(json.dumps(command, indent=2), encoding='utf-8')
    print('Running corrected EVALUATION ONLY; no training.', flush=True)
    code = subprocess.call(command)
    if code:
        raise SystemExit(code)
    print('SEMANTIC_INCREMENT_EVALUATION_RECOVERED', evidence, flush=True)


if __name__ == '__main__':
    main()
