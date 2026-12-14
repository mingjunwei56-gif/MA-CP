import copy
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np
from linear_guard import fit_model, predict, raw_features
from run_local import execute, evaluate


def rows_fixture():
    rows = []
    for role, scenes in (('fit', 4), ('calibration', 1), ('module_holdout', 1)):
        for s in range(scenes):
            for x in (-2., -1., 1., 2.):
                y = dict(xy_gain_m=x, yaw_gain_deg=2*x, dominance='joint_improvement' if x > 0 else 'joint_harm')
                before = dict(xy_m=5., yaw_deg=10.); after = dict(xy_m=5.-x, yaw_deg=10.-2*x)
                rows.append(dict(sample_id=f'{role}:{s}:{x}', metadata=dict(role=role, scene_id=f'{role}_{s}'), condition='pose_mixture',
                    features=dict(signal=x, optional=None if x < 0 else x, original_gate_accepted=1, candidate_eligible=1),
                    labels=dict(candidate_outcome=y, original_applied_error=after, before=before), candidate_label=y['dominance']))
    return rows, list(rows[0]['features'])


class LinearTests(unittest.TestCase):
    def test_no_calibration_or_holdout_fit(self):
        rows, names = rows_fixture()
        with self.assertRaisesRegex(ValueError, 'Fit scenes ONLY'): fit_model(rows, names)

    def test_predictions_need_only_observables(self):
        rows, names = rows_fixture(); model = fit_model([r for r in rows if r['metadata']['role'] == 'fit'], names)
        self.assertEqual(list(inspect.signature(predict).parameters), ['model', 'features'])
        self.assertTrue(predict(model, rows[2]['features'])['accepted']); self.assertFalse(predict(model, rows[0]['features'])['accepted'])
        with self.assertRaisesRegex(ValueError, 'whitelist'): predict(model, dict(rows[0]['features'], truth=1))

    def test_holdout_labels_cannot_change_model_or_prediction(self):
        rows, names = rows_fixture(); original = copy.deepcopy(rows)
        a, predictions, _, _ = execute(rows, names)
        for r in rows:
            if r['metadata']['role'] != 'fit': r['labels']['candidate_outcome']['xy_gain_m'] = -999
        b, other, _, _ = execute(rows, names)
        self.assertEqual(a, b); self.assertEqual(predictions, other)
        self.assertNotEqual(rows, original)

    def test_missing_scaler_is_fit_only_and_no_input_mutation(self):
        rows, names = rows_fixture(); before = copy.deepcopy(rows); model, _, _, _ = execute(rows, names)
        self.assertEqual(rows, before)
        rows[-1]['features']['signal'] = 1e10
        other, _, _, _ = execute(rows, names)
        self.assertEqual(model, other)

    def test_scene_leaveout_excludes_all_same_scene_samples(self):
        rows, names = rows_fixture(); model, pred, loso, groups = execute(rows, names)
        self.assertEqual(len(loso['folds']), 4)
        lookup = {r['sample_id']: r['metadata']['scene_id'] for r in rows}
        for held, record in loso['folds'].items():
            self.assertNotIn(held, record['fit_scenes']); self.assertEqual(len(record['fit_scenes']), 3)
            self.assertTrue(all(lookup[sid] != held for sid in record['fit_sample_ids']))

    def test_guard_never_expands_gate_or_accepts_missing_candidate(self):
        rows, names = rows_fixture(); model = fit_model([r for r in rows if r['metadata']['role'] == 'fit'], names)
        for flag in ('original_gate_accepted', 'candidate_eligible'):
            features = dict(rows[3]['features']); features[flag] = 0
            self.assertFalse(predict(model, features)['accepted'])

    def test_all_reject_is_not_perfect_precision(self):
        rows, names = rows_fixture(); decisions = {r['sample_id']: dict(accepted=False) for r in rows}
        report = evaluate(rows, decisions)['module_holdout/pose_mixture']['linear_guard']
        self.assertEqual(report['accepted'], 0); self.assertIsNone(report['joint_improvement_fraction_of_accepted'])
        self.assertEqual(report['pooled_mean_error'], dict(xy_m=5., yaw_deg=10.))

    def test_constant_features_are_supported(self):
        rows, names = rows_fixture(); train = [r for r in rows if r['metadata']['role'] == 'fit']
        for r in train: r['features'] = dict.fromkeys(names, 1.)
        model = fit_model(train, names); self.assertEqual(model['active_columns'], [])
        self.assertTrue(np.isfinite(predict(model, train[0]['features'])['predicted_xy_gain_m']))


if __name__ == '__main__': unittest.main(verbosity=2)
