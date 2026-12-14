"""Read-only pilot diagnosis. No fitting, threshold search, inference or AP."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
CLASSES = ('joint_improvement', 'joint_harm', 'mixed', 'neutral', 'candidate_unavailable')
ROLES = ('fit', 'calibration', 'module_holdout')
CONDITIONS = ('clean', 'pose_mixture')
METRICS = ('xy_m', 'yaw_deg')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def finite_number(x):
    return type(x) in (int, float) and math.isfinite(x)


def verify_outcome(before, after, value):
    gains = [before[m] - after[m] for m in METRICS]
    eps = 1e-9  # Original label definition, not a newly selected gate.
    if all(abs(g) <= eps for g in gains): label = 'neutral'
    elif all(g >= -eps for g in gains): label = 'joint_improvement'
    elif all(g <= eps for g in gains): label = 'joint_harm'
    else: label = 'mixed'
    if value['dominance'] != label: raise ValueError('Stored outcome label differs from errors')
    for name, gain in zip(('xy_gain_m', 'yaw_gain_deg'), gains):
        if not finite_number(value[name]) or not math.isclose(value[name], gain, abs_tol=1e-12, rel_tol=1e-9):
            raise ValueError('Stored outcome gain differs from errors')


def load_run(root):
    root = Path(root).resolve(); result = read(root / 'result.json')
    if result['status'] != 'RELIABILITY_SCENE_DATA_PILOT_COMPLETED': raise ValueError('Incomplete data pilot')
    if result['training'] or result['AP_evaluated'] or result['official_test_sampled']: raise ValueError('Unexpected data scope')
    required = {'observables.jsonl', 'labels.jsonl', 'observations.zip', 'evaluation_only.zip', 'feature_schema.json', 'plan.json', 'provenance.json'}
    if set(result['files_sha256']) != required: raise ValueError('Unexpected pilot file ledger')
    for name in sorted(required):
        if sha(root / name) != result['files_sha256'][name]: raise ValueError('Input hash mismatch: ' + name)
    schema = read(root / 'feature_schema.json'); plan = read(root / 'plan.json'); provenance = read(root / 'provenance.json')
    if plan['selected_scenes'] != result['scene_roles'] or plan['official_test_sampled']: raise ValueError('Scene role mismatch')
    scenes = plan['selected_scenes']
    if set(scenes) != set(ROLES) or any(set(scenes[a]) & set(scenes[b]) for i, a in enumerate(ROLES) for b in ROLES[:i]):
        raise ValueError('Roles must be scene disjoint')
    allowed = schema['allowed_feature_names']
    if not allowed or len(set(allowed)) != len(allowed): raise ValueError('Invalid feature whitelist')
    def rows(name):
        values = [json.loads(s) for s in (root / name).read_text(encoding='utf-8').splitlines() if s.strip()]
        indexed = {r['sample_id']: r for r in values}
        if len(indexed) != len(values): raise ValueError('Duplicate sample_id: ' + name)
        return indexed
    observations, labels = rows('observables.jsonl'), rows('labels.jsonl')
    if observations.keys() != labels.keys() or len(observations) != result['sample_count']: raise ValueError('ID/count mismatch')
    planned = {(s['role'], s['official_source'], s['scene_id'], s['dataset_index'], s['timestamp_key']) for s in plan['samples']}
    seen = set(); checked = []; counts = Counter(); paired = defaultdict(set)
    for sample_id, row in observations.items():
        target = labels[sample_id]; meta, features, y = row['metadata'], row['features'], target['labels']
        role, condition = meta['role'], target['condition']
        if role not in ROLES or condition not in CONDITIONS: raise ValueError('Unknown role/condition')
        if meta['scene_id'] not in scenes[role]: raise ValueError('Scene assigned to wrong role')
        key = tuple(meta[k] for k in ('role', 'official_source', 'scene_id', 'dataset_index', 'timestamp_key'))
        if key not in planned or meta['official_source'] == 'test': raise ValueError('Sample not in plan')
        unit = key + (meta['sender_id'], meta['receiver_id'])
        if (unit, condition) in seen: raise ValueError('Duplicate agent-frame/condition')
        seen.add((unit, condition)); paired[unit].add(condition)
        if set(features) != set(allowed) or any(v is not None and not finite_number(v) for v in features.values()):
            raise ValueError('Invalid observable schema/value')
        if features['candidate_eligible'] not in (0, 1) or features['original_gate_accepted'] not in (0, 1): raise ValueError('Invalid gate flag')
        available = y['candidate_error'] is not None
        if bool(features['candidate_eligible']) != available or (y['candidate_outcome'] is not None) != available:
            raise ValueError('Candidate availability mismatch')
        for error in (y['before'], y['original_applied_error'], y['candidate_error']):
            if error is not None and (set(error) != set(METRICS) or any(not finite_number(v) or v < 0 for v in error.values())):
                raise ValueError('Invalid offline pose error')
        verify_outcome(y['before'], y['original_applied_error'], y['original_applied_outcome'])
        if available: verify_outcome(y['before'], y['candidate_error'], y['candidate_outcome'])
        accepted = bool(features['original_gate_accepted'])
        if accepted and not available: raise ValueError('Accepted candidate unavailable')
        for metric in METRICS:
            expected = y['candidate_error'][metric] if accepted else y['before'][metric]
            if not math.isclose(y['original_applied_error'][metric], expected, abs_tol=1e-8, rel_tol=1e-7):
                raise ValueError('Original gate/action inconsistent')
        label = y['candidate_outcome']['dominance'] if available else 'candidate_unavailable'
        counts['/'.join((role, condition, label))] += 1
        communication = row['communication']
        for name in ('summary_bytes', 'original_applied_correction_bytes'):
            if type(communication[name]) is not int or communication[name] < 0: raise ValueError('Invalid application byte count')
        checked.append(dict(sample_id=sample_id, metadata=meta, condition=condition, features=features, labels=y, candidate_label=label, communication=communication))
    if any(v != set(CONDITIONS) for v in paired.values()): raise ValueError('Clean/noisy agent-frame pairs differ')
    if dict(counts) != result['candidate_label_counts']: raise ValueError('Source class counts differ')
    if provenance['training'] or provenance['AP_evaluated']: raise ValueError('Unexpected provenance scope')
    return checked, result, schema


def distribution(values):
    values = sorted(values)
    if not values: return dict(count=0, min=None, p50=None, max=None, mean=None)
    return dict(count=len(values), min=values[0], p50=statistics.median(values), max=values[-1], mean=statistics.mean(values))


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__); answer = [0.] * len(values); i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]: j += 1
        for k in range(i, j): answer[order[k]] = (i + j - 1) / 2 + 1
        i = j
    return answer


def spearman(pairs):
    if len(pairs) < 3: return None
    x, y = (ranks(list(v)) for v in zip(*pairs)); mx, my = statistics.mean(x), statistics.mean(y)
    xx = sum((v - mx) ** 2 for v in x); yy = sum((v - my) ** 2 for v in y)
    if not xx or not yy: return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(xx * yy)


def summarize(rows):
    counts = Counter(r['candidate_label'] for r in rows)
    gates = {}
    for accepted in (False, True):
        subset = [r for r in rows if bool(r['features']['original_gate_accepted']) == accepted]
        gates['accepted' if accepted else 'rejected'] = dict(samples=len(subset), candidate_labels=dict(Counter(r['candidate_label'] for r in subset)),
            applied_labels=dict(Counter(r['labels']['original_applied_outcome']['dominance'] for r in subset)))
    baselines = {}
    # Diagnose fixed recorded actions only. No new reliability gate is fitted.
    for mode in ('reject_all', 'original_gate', 'all_eligible_candidates'):
        errors = []
        for row in rows:
            y = row['labels']
            errors.append(y['before'] if mode == 'reject_all' else y['original_applied_error'] if mode == 'original_gate' else y['candidate_error'] or y['before'])
        baselines[mode] = {m: distribution([e[m] for e in errors]) for m in METRICS}
    return dict(samples=len(rows), candidate_labels={k: counts[k] for k in CLASSES}, original_gate=gates,
        recorded_action_error_baselines=baselines,
        communication={key: sum(r['communication'][key] for r in rows) for key in ('summary_bytes', 'original_applied_correction_bytes')} if rows and 'communication' in rows[0] else None)


def associations(rows, names):
    eligible = [r for r in rows if r['labels']['candidate_outcome'] is not None]
    answer = {}
    for name in names:
        values = [(r['features'][name], r['labels']['candidate_outcome']) for r in eligible if r['features'][name] is not None]
        answer[name] = dict(available=len(values), missing=len(eligible)-len(values),
            by_candidate_label={label: distribution([r['features'][name] for r in eligible if r['candidate_label'] == label and r['features'][name] is not None]) for label in CLASSES[:-1]},
            spearman_xy_gain=spearman([(x, y['xy_gain_m']) for x, y in values]),
            spearman_yaw_gain=spearman([(x, y['yaw_gain_deg']) for x, y in values]))
    return answer


def analyze(root):
    rows, source, schema = load_run(root)
    groups = {}; scenes = {}; feature_groups = {}
    for role in ROLES:
        for condition in CONDITIONS:
            subset = [r for r in rows if r['metadata']['role'] == role and r['condition'] == condition]
            key = role + '/' + condition
            groups[key] = summarize(subset)
            # Keep all features in whitelist order; no best-feature selection.
            feature_groups[key] = associations(subset, schema['allowed_feature_names'])
        for scene in source['scene_roles'][role]:
            scenes[role + '/' + scene] = {}
            for condition in CONDITIONS:
                subset = [r for r in rows if r['metadata']['role'] == role and r['metadata']['scene_id'] == scene and r['condition'] == condition]
                scenes[role + '/' + scene][condition] = dict(summary=summarize(subset), exploratory_feature_associations=associations(subset, schema['allowed_feature_names']))
    warnings = []
    for key, group in groups.items():
        if group['candidate_labels']['joint_improvement'] < 5: warnings.append(key + ': fewer than 5 jointly improving candidates; no reliable positive-recall claim')
        if not group['samples']: warnings.append(key + ': no remote samples')
    return dict(status='RELIABILITY_PILOT_DIAGNOSIS_COMPLETED', sample_count=len(rows), groups=groups, scenes=scenes,
        exploratory_feature_associations=feature_groups, warnings=warnings,
        source_result_sha256=sha(Path(root) / 'result.json'), source_files_sha256=source['files_sha256'],
        checks=dict(input_hashes=True, ids_and_source_class_counts=True, scene_disjoint=True, paired_conditions=True, outcome_recomputed=True, original_gate_action_consistent=True),
        training=False, thresholds_changed=False, AP_evaluated=False,
        scope='Descriptive offline geometry only. Scene/frame/neighbor observations are dependent. Correlations are exploratory, with no p-values, fitted gate, model accuracy, calibrated probability or causal claim. Clean/noisy and roles remain separate; holdout is not used to select settings. Reject-all baseline is mandatory; geometry is not detection-task utility.')


def render(result):
    lines = ['可靠性试采离线诊断：只分析，不训练、不调门槛、不计算AP。', '改善/恶化均指平移与航向共同改善/恶化；mixed表示取舍。', '']
    for key, value in result['groups'].items():
        lines.append(key + ' samples=' + str(value['samples']) + ' candidate_labels=' + str(value['candidate_labels']))
        for gate, item in value['original_gate'].items():
            lines.append('  original_' + gate + ': n=' + str(item['samples']) + ' candidate=' + str(item['candidate_labels']))
        for mode, errors in value['recorded_action_error_baselines'].items():
            lines.append('  ' + mode + ': mean_xy_m=' + str(errors['xy_m']['mean']) + ' mean_yaw_deg=' + str(errors['yaw_deg']['mean']))
    lines += ['', '逐场景统计及所有可观测特征的分布/秩相关见result.json。', '相关性仅为探索性描述；不得从这些场景挑选阈值后宣称独立留出验证。', '本轮不证明可靠性模型有效，也不证明AP改善。', *result['warnings']]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    from analysis_release import verify
    release = verify()
    out = (args.output_dir or HERE / 'runs' / ('diagnosis_' + datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists(): raise FileExistsError(out)
    result = analyze(args.input_run); result['analysis_source_sha256'] = release; result['input_run'] = str(args.input_run.resolve())
    # Do not write anything into source evidence.
    if out == args.input_run.resolve() or args.input_run.resolve() in out.parents: raise ValueError('Output must be outside source run')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'diagnosis.txt').write_text(render(result), encoding='utf-8')
    for key, value in result['groups'].items():
        print(key, 'candidate_labels:', value['candidate_labels'], 'original_accepted:', value['original_gate']['accepted']['samples'],
            'accepted_candidate_labels:', value['original_gate']['accepted']['candidate_labels'])
    print(result['status'], 'samples:', result['sample_count'], 'checks:', all(result['checks'].values()))
    print('full_result:', out / 'result.json')


if __name__ == '__main__': main()
