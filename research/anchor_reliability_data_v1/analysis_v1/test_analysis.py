import copy
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from analyze import analyze, sha, spearman, ranks, verify_outcome


def save(path, data): path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def write_rows(path, rows): path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def gain(before, after):
    xy, yaw = before['xy_m'] - after['xy_m'], before['yaw_deg'] - after['yaw_deg']
    label = 'neutral' if xy == yaw == 0 else 'joint_improvement' if xy >= 0 and yaw >= 0 else 'joint_harm' if xy <= 0 and yaw <= 0 else 'mixed'
    return dict(xy_gain_m=xy, yaw_gain_deg=yaw, dominance=label)


def rehash(root, name):
    result = json.loads((root / 'result.json').read_text()); result['files_sha256'][name] = sha(root / name); save(root / 'result.json', result)


def fixture(root):
    roles = ('fit', 'calibration', 'module_holdout'); observations = []; labels = []; count = Counter(); planned = []
    scenes = {r: [r + '_scene'] for r in roles}
    for i, role in enumerate(roles):
        meta = dict(role=role, official_source='validate' if role == 'calibration' else 'train', scene_id=scenes[role][0], dataset_index=i,
                    timestamp_key='000005', sender_id='2', receiver_id='1', group_id=role)
        planned.append(copy.deepcopy(meta))
        for condition in ('clean', 'pose_mixture'):
            sample_id = role + ':' + condition; clean = condition == 'clean'
            before = dict(xy_m=0. if clean else .3, yaw_deg=0. if clean else .5)
            available = not (role == 'calibration' and clean)
            after = dict(xy_m=.1 if clean else .2, yaw_deg=.1 if clean else (.7 if role == 'calibration' else .3)) if available else None
            accepted = available and not (role == 'module_holdout' and not clean)
            applied = after if accepted else before
            y = dict(before=before, original_applied_error=applied, original_applied_outcome=gain(before, applied), candidate_error=after,
                     candidate_outcome=gain(before, after) if available else None)
            features = dict(candidate_eligible=int(available), original_gate_accepted=int(accepted), signal=None if not available else float(i), constant=1.)
            observations.append(dict(sample_id=sample_id, metadata=meta, features=features, communication=dict(summary_bytes=100, original_applied_correction_bytes=20)))
            labels.append(dict(sample_id=sample_id, condition=condition, labels=y))
            count[role + '/' + condition + '/' + (y['candidate_outcome']['dominance'] if available else 'candidate_unavailable')] += 1
    write_rows(root / 'observables.jsonl', observations); write_rows(root / 'labels.jsonl', labels)
    (root / 'observations.zip').write_bytes(b'fixture-observable-archive'); (root / 'evaluation_only.zip').write_bytes(b'fixture-evaluation-archive')
    save(root / 'feature_schema.json', dict(allowed_feature_names=list(observations[0]['features'])))
    save(root / 'plan.json', dict(selected_scenes=scenes, samples=planned, official_test_sampled=False))
    save(root / 'provenance.json', dict(training=False, AP_evaluated=False))
    files = ('observables.jsonl', 'labels.jsonl', 'observations.zip', 'evaluation_only.zip', 'feature_schema.json', 'plan.json', 'provenance.json')
    save(root / 'result.json', dict(status='RELIABILITY_SCENE_DATA_PILOT_COMPLETED', training=False, AP_evaluated=False, official_test_sampled=False,
         scene_roles=scenes, candidate_label_counts=dict(count), sample_count=6, files_sha256={n: sha(root / n) for n in files}))


class AnalysisTests(unittest.TestCase):
    def test_groups_baselines_and_no_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); before = {p.name: sha(p) for p in root.iterdir()}
            report = analyze(root)
            self.assertEqual(report['sample_count'], 6); self.assertTrue(all(report['checks'].values()))
            self.assertFalse(report['training']); self.assertFalse(report['thresholds_changed']); self.assertFalse(report['AP_evaluated'])
            self.assertEqual(report['groups']['fit/clean']['candidate_labels']['joint_harm'], 1)
            g = report['groups']['module_holdout/pose_mixture']
            self.assertEqual(g['original_gate']['rejected']['candidate_labels']['joint_improvement'], 1)
            self.assertEqual(g['recorded_action_error_baselines']['reject_all']['xy_m']['mean'], .3)
            self.assertEqual(g['recorded_action_error_baselines']['original_gate']['xy_m']['mean'], .3)
            self.assertEqual(g['recorded_action_error_baselines']['all_eligible_candidates']['xy_m']['mean'], .2)
            self.assertEqual(g['communication']['summary_bytes'], 100)
            self.assertEqual(before, {p.name: sha(p) for p in root.iterdir()})

    def test_hash_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); (root / 'observations.zip').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Input hash mismatch'): analyze(root)

    def test_duplicate_id_rejected_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root)
            path = root / 'observables.jsonl'; path.write_text(path.read_text() + path.read_text().splitlines()[0] + '\n')
            rehash(root, path.name)
            with self.assertRaisesRegex(ValueError, 'Duplicate sample_id'): analyze(root)

    def test_role_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); p = json.loads((root / 'plan.json').read_text()); r = json.loads((root / 'result.json').read_text())
            p['selected_scenes']['module_holdout'] = p['selected_scenes']['fit']; r['scene_roles'] = p['selected_scenes']
            save(root / 'plan.json', p); save(root / 'result.json', r); rehash(root, 'plan.json')
            with self.assertRaisesRegex(ValueError, 'scene disjoint'): analyze(root)

    def test_false_geometry_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); rows = [json.loads(s) for s in (root / 'labels.jsonl').read_text().splitlines()]
            rows[0]['labels']['candidate_outcome']['dominance'] = 'joint_improvement'
            write_rows(root / 'labels.jsonl', rows); rehash(root, 'labels.jsonl')
            with self.assertRaisesRegex(ValueError, 'Stored outcome label'): analyze(root)

    def test_original_rejection_must_mean_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); rows = [json.loads(s) for s in (root / 'labels.jsonl').read_text().splitlines()]
            y = rows[-1]['labels']; y['original_applied_error'] = y['candidate_error']; y['original_applied_outcome'] = y['candidate_outcome']
            write_rows(root / 'labels.jsonl', rows); rehash(root, 'labels.jsonl')
            with self.assertRaisesRegex(ValueError, 'gate/action inconsistent'): analyze(root)

    def test_tie_ranks_missing_and_no_accuracy_claim(self):
        self.assertEqual(ranks([3, 1, 1]), [3., 1.5, 1.5]); self.assertAlmostEqual(spearman([(1, 3), (2, 2), (3, 1)]), -1.)
        self.assertIsNone(spearman([(1, 3), (1, 2), (1, 1)])); self.assertIsNone(spearman([(1, 3), (2, 2)]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); r = analyze(root)
            self.assertEqual(r['exploratory_feature_associations']['calibration/clean']['signal']['available'], 0)
            self.assertIsNone(r['exploratory_feature_associations']['fit/clean']['constant']['spearman_xy_gain'])
            self.assertIn('fit/fit_scene', r['scenes']); self.assertNotIn('accuracy', r)

    def test_mixed_kept_separate_and_counts_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); fixture(root); r = analyze(root)
            self.assertEqual(r['groups']['calibration/pose_mixture']['candidate_labels']['mixed'], 1)
            source = json.loads((root / 'result.json').read_text()); source['candidate_label_counts'] = {}; save(root / 'result.json', source)
            with self.assertRaisesRegex(ValueError, 'Source class counts differ'): analyze(root)


if __name__ == '__main__': unittest.main(verbosity=2)
