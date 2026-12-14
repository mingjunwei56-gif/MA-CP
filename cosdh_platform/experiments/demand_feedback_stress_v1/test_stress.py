"""Larger amplitudes reuse the exact validated demand operation and RNG stream."""
import copy
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch
from stress_support import REFERENCE,profiles
from stress_release import HERE,read
from stress_intervention import StressIntervention
from stress_analysis import validate_weak,compare_weak,describe
from feedback_intervention import FeedbackIntervention
from evaluate_stress import equal_tree

spec=importlib.util.spec_from_file_location('_stress_original_test_operators',REFERENCE/'test_feedback.py')
operators=importlib.util.module_from_spec(spec);spec.loader.exec_module(operators)
SETTINGS=read(HERE/'settings.json');PLAN=profiles(SETTINGS)

class Tests(unittest.TestCase):
    def test_declared_levels_and_ten_modes(self):
        self.assertEqual([(p['translation_std_m_each'],p['rotation_std_deg_each']) for p in SETTINGS['profiles']],[(.5,1.),(1.,2.),(2.,5.)])
        self.assertEqual(len(PLAN),6);self.assertEqual(len(SETTINGS['modes']),10);self.assertEqual(SETTINGS['seed'],303)
        for row in PLAN.values():
            for axis in ('x','y','z'):self.assertGreater(row['std'][axis],.2)
            for axis in ('roll','yaw','pitch'):self.assertGreater(row['std'][axis],.5)
    def test_native_and_zero_match_unmodified_original(self):
        model,batch,feedback=operators.fixture();adapter=StressIntervention(model,SETTINGS,operators.normalize,operators.world)
        with torch.no_grad():
            native=operators.infer(model,{k:dict(v) for k,v in batch.items()})
            for name in ('native_reference','zero_identity'):
                with adapter.mode(name,batch,feedback) as variant:actual=operators.infer(model,variant)
                self.assertTrue(equal_tree(native,actual))
        self.assertEqual(adapter.settings,SETTINGS)
    def test_age_only_matches_completed_adapter_and_features_stay_current(self):
        model,batch,feedback=operators.fixture();old=FeedbackIntervention(model,operators.SETTINGS,operators.normalize,operators.world)
        new=StressIntervention(model,SETTINGS,operators.normalize,operators.world)
        with torch.no_grad():
            with old.mode('feedback_age1',batch,feedback) as variant:expected=operators.infer(model,variant)
            expected_masks=old.masks
            with new.mode('feedback_age1',batch,feedback) as variant:actual=operators.infer(model,variant)
        self.assertTrue(equal_tree(expected,actual));self.assertTrue(equal_tree(expected_masks,new.masks));self.assertEqual(new.metadata['age_saved_frames'],1)
    def test_all_larger_cases_keep_features_confidence_affine_and_late_identical(self):
        model,batch,feedback=operators.fixture();adapter=StressIntervention(model,SETTINGS,operators.normalize,operators.world)
        before=operators.tree_hash(batch)
        with torch.no_grad():
            with adapter.mode('native_reference',batch,feedback) as variant:operators.infer(model,variant)
            inputs,confidence,late=adapter.inputs,adapter.feedback_audit,adapter.late_outputs
            for name,row in PLAN.items():
                with adapter.mode(name,batch,feedback) as variant:operators.infer(model,variant)
                self.assertTrue(equal_tree(inputs,adapter.inputs));self.assertTrue(equal_tree(confidence,adapter.feedback_audit));self.assertTrue(equal_tree(late,adapter.late_outputs))
                self.assertEqual(adapter.metadata['stress_mode'],name);self.assertEqual(adapter.metadata['pose_std'],row['std'])
                self.assertEqual(adapter.metadata['age_saved_frames'],int(name.startswith('joint_')))
                self.assertEqual(before,operators.tree_hash(batch));self.assertEqual(adapter.settings,SETTINGS)
    def test_same_normal_draws_across_levels_ages_and_scales(self):
        model,batch,feedback=operators.fixture();adapter=StressIntervention(model,SETTINGS,operators.normalize,operators.world);standardized=None
        with torch.no_grad():
            for name,row in PLAN.items():
                with adapter.mode(name,batch,feedback) as variant:operators.infer(model,variant)
                error=adapter.metadata['pose_error'];normal=np.array([error[k]/row['std'][k] for k in SETTINGS['pose_order']])
                if standardized is None:standardized=normal
                else:np.testing.assert_allclose(normal,standardized,atol=1e-15)
                self.assertEqual(set(adapter.masks),{0,1,2})
    def test_settings_and_methods_restore_on_exception(self):
        model,batch,feedback=operators.fixture();adapter=StressIntervention(model,SETTINGS,operators.normalize,operators.world)
        with self.assertRaises(RuntimeError):
            with adapter.mode('joint_t2_r5',batch,feedback):raise RuntimeError('synthetic failure')
        self.assertEqual(adapter.settings,SETTINGS);self.assertFalse(adapter.active)
        for module in model.fusion_net:self.assertNotIn('forward',module.naive_communication.__dict__)
        with torch.no_grad(),adapter.mode('zero_identity',batch,feedback) as variant:
            with self.assertRaises(RuntimeError):
                with adapter.mode('pose_t05_r1',batch,feedback):pass
            operators.infer(model,variant)
    def test_weak_reference_checks_fail_instead_of_retuning(self):
        fields=dict(gt_sha256='gt',frame_indices_sha256='i',fixed_inputs_sha256='f',clean_links_sha256='l')
        weak=dict(status='DEMAND_FEEDBACK_EVALUATE_OK',reference_status='MATCHED',reference_errors=[],completed_frames=2090,epoch=26,seed=303,
            settings=operators.SETTINGS,results={n:dict(ap30=.9,ap50=.8,ap70=.7) for n in ('native_reference','zero_identity','feedback_age1','ego')},**fields)
        validate_weak(weak,SETTINGS);report=dict(results=copy.deepcopy(weak['results']),**fields)
        self.assertFalse(compare_weak(report,weak,True));report['results']['feedback_age1']['ap70']=.6;self.assertTrue(compare_weak(report,weak,True))
        bad=copy.deepcopy(weak);bad['seed']=304
        with self.assertRaises(ValueError):validate_weak(bad,SETTINGS)
    def test_summary_has_all_profiles_and_no_monotonicity_enforcement(self):
        rows={m:dict(ap70=.8) for m in SETTINGS['modes']};rows['ego']['ap70']=.6;rows['joint_t2_r5']['ap70']=.81
        report=describe(rows);self.assertEqual(len(report['groups']),10);self.assertEqual(len(report['feedback_age_pose_descriptive_contrasts_pp']),3)
        self.assertGreater(report['groups']['joint_t2_r5']['change_vs_native_pp'],0.)

if __name__=='__main__':unittest.main(verbosity=2)
