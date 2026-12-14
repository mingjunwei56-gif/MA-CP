"""Exploratory fixed linear guard on frozen recorded candidates. No GPU/AP."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys

from linear_guard import fit_model, predict, SETTINGS

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent / 'anchor_reliability_data_v1/analysis_v1'
sys.path.insert(0, str(ANALYSIS))
from analyze import load_run, sha, ROLES, CONDITIONS, METRICS, CLASSES


def evaluate(rows, predictions):
    groups = {}
    for role in ROLES:
        for condition in CONDITIONS:
            subset = [r for r in rows if r['metadata']['role'] == role and r['condition'] == condition]
            if not subset: continue
            modes = {}
            for mode in ('reject_all', 'original_gate', 'linear_guard'):
                actions = []; errors = []; by_scene = defaultdict(list)
                for r in subset:
                    accepted = False if mode == 'reject_all' else bool(r['features']['original_gate_accepted']) if mode == 'original_gate' else predictions[r['sample_id']]['accepted']
                    if accepted and not r['features']['original_gate_accepted']: raise AssertionError('Guard expanded original gate')
                    error = r['labels']['original_applied_error'] if accepted else r['labels']['before']
                    errors.append(error); by_scene[r['metadata']['scene_id']].append(error)
                    if accepted: actions.append(r)
                labels = Counter(r['candidate_label'] for r in actions)
                modes[mode] = dict(samples=len(subset), accepted=len(actions), accepted_labels={k: labels[k] for k in CLASSES},
                    joint_improvement_fraction_of_accepted=labels['joint_improvement'] / len(actions) if actions else None,
                    pooled_mean_error={m: statistics.mean(e[m] for e in errors) for m in METRICS},
                    scene_mean_error={s: {m: statistics.mean(e[m] for e in es) for m in METRICS} for s, es in by_scene.items()},
                    scene_balanced_mean_error={m: statistics.mean(statistics.mean(e[m] for e in es) for es in by_scene.values()) for m in METRICS})
            groups[role + '/' + condition] = modes
    return groups


def execute(rows, names):
    training = [r for r in rows if r['metadata']['role'] == 'fit']
    # Settings fixed in source; calibration/holdout labels never enter fitting.
    model = fit_model(training, names)
    predictions = {r['sample_id']: predict(model, r['features']) for r in rows}
    folds = {}; oof = {}
    for held_scene in model['fit_scenes']:
        train = [r for r in training if r['metadata']['scene_id'] != held_scene]
        validation = [r for r in training if r['metadata']['scene_id'] == held_scene]
        fold_model = fit_model(train, names)
        if held_scene in fold_model['fit_scenes']: raise AssertionError('Scene leaked into leave-one-scene-out fit')
        fold_predictions = {r['sample_id']: predict(fold_model, r['features']) for r in validation}; oof.update(fold_predictions)
        folds[held_scene] = dict(fit_scenes=fold_model['fit_scenes'], fit_sample_ids=fold_model['fit_sample_ids'], groups=evaluate(validation, fold_predictions))
    return model, predictions, dict(folds=folds, combined=evaluate(training, oof)), evaluate(rows, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    pinned = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    for path, value in pinned.items():
        if sha(HERE / path) != value: raise ValueError('Fixed baseline source changed: ' + path)
    root = args.input_run.resolve(); rows, source, schema = load_run(root)
    input_hashes = {p.name: sha(p) for p in root.iterdir() if p.is_file()}
    out = (args.output_dir or HERE / 'runs' / ('fixed_' + datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists(): raise FileExistsError(out)
    if out == root or root in out.parents: raise ValueError('Output must be outside source run')
    model, predictions, loso, groups = execute(rows, schema['allowed_feature_names'])
    if input_hashes != {p.name: sha(p) for p in root.iterdir() if p.is_file()}: raise AssertionError('Original evidence changed')
    out.mkdir(parents=True, exist_ok=False)
    result = dict(status='FIXED_LINEAR_RELIABILITY_BASELINE_COMPLETED', input_run=str(root), input_sha256=input_hashes,
        source_sha256=pinned, settings=SETTINGS, sample_count=len(rows), fitted_candidate_count=len(model['fit_sample_ids']),
        fitted_scenes=model['fit_scenes'], final_model_groups=groups, fit_leave_one_scene_out=loso,
        neural_training=False, linear_fit=True, AP_evaluated=False, original_algorithm_modified=False,
        limitation='Exploratory small pilot; scene holdout outcomes already inspected. No untouched validation, calibrated confidence, causal proof or claim that all observable information is insufficient. No settings chosen from calibration/holdout; no threshold sweep. Candidate/action labels are geometric, not task utility.')
    def save(name, value): (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    save('model.json', model); save('result.json', result)
    with (out / 'decisions.jsonl').open('x', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(dict(sample_id=r['sample_id'], metadata=r['metadata'], condition=r['condition'], prediction=predictions[r['sample_id']],
                                    offline_candidate_outcome=r['labels']['candidate_outcome']), allow_nan=False) + '\n')
    lines = ['固定双输出线性可靠性基线：只用fit场景拟合；校准/留出不参与拟合、预处理或门槛选择。',
             'XY与yaw分别回归；仅当两者预测收益均>0且原门槛已接受，才保留原校正。',
             'lambda=1；未搜索参数。不是神经网络/校准成功概率/任务效用网络。', '']
    for key, modes in groups.items():
        for mode, record in modes.items():
            e = record['pooled_mean_error']
            line = f"{key} {mode}: accepted={record['accepted']}/{record['samples']} xy_m={e['xy_m']:.6f} yaw_deg={e['yaw_deg']:.6f} accepted_labels={record['accepted_labels']}"
            lines.append(line)
            if mode == 'linear_guard': print(line)
    lines += ['', 'fit四场景留一结果：']
    for key, modes in loso['combined'].items():
        for mode, record in modes.items(): lines.append(key + '/' + mode + ': ' + json.dumps(record, ensure_ascii=False))
    lines += ['', result['limitation']]
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(result['status'], 'fit_candidates:', result['fitted_candidate_count'], 'full_result:', out / 'result.json')


if __name__ == '__main__': main()
