"""Substantive CPU history/selection integration with original CoSDH operators."""
import copy
import importlib.util
import random
import unittest
import numpy as np
import torch
from age_support import HERE,REFERENCE,STRESS,MODE_AGES,REFERENCE_MODES,validate_plan
from age_release import read
from age_data import MultiAgeFeedbackDataset,tree_hash,common_indices
from age_intervention import AgeStressIntervention
from age_analysis import validate_stress,compare_stress,describe
from evaluate_age import equal_tree
from stress_intervention import StressIntervention
from feedback_data import FeedbackDataset
from feedback_geometry import geometry

spec=importlib.util.spec_from_file_location('_age_original_operators',REFERENCE/'test_feedback.py')
op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
SETTINGS=read(HERE/'settings.json');OLD_SETTINGS=read(STRESS/'settings.json')

def fixture():
    model,batch,row=op.fixture();histories={}
    for age in (1,2,3,4):
        value=copy.deepcopy(row);value['scene']=0;value['source_frame']=value['frame']-age;value['source_pose']=np.array([-float(age),0,0,0,0,0])
        value['voxel_coords']=torch.tensor([[0,0,2,age]])
        histories[age]=value
    return model,batch,histories

def reference_report():
    cases=['native_reference','zero_identity','pose_t2_r5','joint_t2_r5','ego']
    return dict(status='DEMAND_STRESS_EVALUATE_OK',reference_status='MATCHED',reference_errors=[],completed_frames=2090,epoch=26,seed=303,
        settings=OLD_SETTINGS,results={name:dict(frames=2090,ap30=.9,ap50=.8,ap70=.7) for name in cases},
        gt_sha256='g',frame_indices_sha256='i',fixed_inputs_sha256='f',clean_links_sha256='l')

class Tests(unittest.TestCase):
    def test_01_fixed_large_errors_and_matched_frame_plan(self):
        self.assertEqual(validate_plan(SETTINGS),MODE_AGES);self.assertEqual(len(SETTINGS['modes']),8)
        self.assertEqual(common_indices([8,16],5),[5,6,7,13,14,15])
        bad=copy.deepcopy(SETTINGS);bad['feedback_pose_std']['z']=1
        with self.assertRaises(ValueError):validate_plan(bad)
    def test_02_four_history_reads_preserve_current_data_and_global_rng(self):
        op.seed();base=op.TinyDataset();expected=base.collate_batch_test([base[13]]);future=(random.random(),np.random.rand(),torch.rand(3))
        op.seed();dataset=MultiAgeFeedbackDataset(op.TinyDataset(),[1,2,3,4]);actual=dataset.collate_batch_test([dataset[13]]);later=(random.random(),np.random.rand(),torch.rand(3))
        self.assertEqual(tree_hash(expected),tree_hash(actual));self.assertEqual(future[:2],later[:2]);self.assertTrue(torch.equal(future[2],later[2]))
        self.assertEqual([dataset.feedback[k]['source_frame'] for k in (1,2,3,4)],[12,11,10,9])
    def test_03_age1_density_bitwise_matches_original_dataset(self):
        op.seed();old=FeedbackDataset(op.TinyDataset(),1);old_item=old[13]
        op.seed();new=MultiAgeFeedbackDataset(op.TinyDataset(),[1,2,3,4]);new_item=new[13]
        self.assertEqual(tree_hash(old_item),tree_hash(new_item));self.assertEqual(tree_hash(old.feedback),tree_hash(new.feedback[1]))
        for row in new.feedback.values():
            self.assertEqual(set(row),set(old.feedback));self.assertTrue(torch.all(row['voxel_coords'][:,0]==0))
    def test_04_scene_boundary_and_missing_receiver_fail(self):
        with self.assertRaises(ValueError):MultiAgeFeedbackDataset(op.TinyDataset(),[1,2,3,4])[11]
        base=op.TinyDataset();retrieve=base.retrieve_base_data
        def without_receiver(index):
            values=retrieve(index)
            if index==10:values.pop(1)
            return values
        base.retrieve_base_data=without_receiver
        with self.assertRaises(ValueError):MultiAgeFeedbackDataset(base,[1,2,3,4])[13]
    def test_05_zero_and_native_match_unmodified_model(self):
        model,batch,histories=fixture();adapter=AgeStressIntervention(model,SETTINGS,op.normalize,op.world)
        with torch.no_grad():
            expected=op.infer(model,{k:dict(v) for k,v in batch.items()})
            for name in ('native_reference','zero_identity'):
                with adapter.mode(name,batch,histories) as variant:actual=op.infer(model,variant)
                self.assertTrue(equal_tree(expected,actual));self.assertEqual(adapter.metadata['age_saved_frames'],0)
    def test_06_pose0_and_joint1_bitwise_match_completed_stress_adapter(self):
        model,batch,histories=fixture();old=StressIntervention(model,OLD_SETTINGS,op.normalize,op.world);new=AgeStressIntervention(model,SETTINGS,op.normalize,op.world)
        with torch.no_grad():
            for name,previous in REFERENCE_MODES.items():
                with old.mode(previous,batch,histories[1]) as variant:expected=op.infer(model,variant)
                masks=old.masks
                with new.mode(name,batch,histories) as variant:actual=op.infer(model,variant)
                self.assertTrue(equal_tree(expected,actual));self.assertTrue(equal_tree(masks,new.masks))
    def test_07_all_ages_preserve_features_logits_geometry_late_and_batch(self):
        model,batch,histories=fixture();adapter=AgeStressIntervention(model,SETTINGS,op.normalize,op.world);before=tree_hash(batch);history_before=tree_hash(histories)
        with torch.no_grad():
            with adapter.mode('native_reference',batch,histories) as variant:op.infer(model,variant)
            inputs,confidence,late=adapter.inputs,adapter.feedback_audit,adapter.late_outputs
            for mode in MODE_AGES:
                with adapter.mode(mode,batch,histories) as variant:op.infer(model,variant)
                self.assertTrue(equal_tree(inputs,adapter.inputs));self.assertTrue(equal_tree(confidence,adapter.feedback_audit));self.assertTrue(equal_tree(late,adapter.late_outputs))
                self.assertEqual(tree_hash(batch),before);self.assertEqual(tree_hash(histories),history_before);self.assertEqual(set(adapter.masks),{0,1,2})
    def test_08_age_source_pose_and_common_error_verified(self):
        model,batch,histories=fixture();adapter=AgeStressIntervention(model,SETTINGS,op.normalize,op.world);error=None
        with torch.no_grad():
            for mode,age in MODE_AGES.items():
                with adapter.mode(mode,batch,histories) as variant:op.infer(model,variant)
                metadata=adapter.metadata;actual=metadata['pose_error']
                if error is None:error=actual
                else:self.assertEqual(error,actual)
                self.assertEqual(metadata['source_frame'],6-age);self.assertEqual(metadata['age_saved_frames'],age)
                row=histories[age if age else 1];source=row['source_pose'] if age else row['current_pose']
                expected,_=geometry(row['current_pose'],source,np.array([actual[k] for k in SETTINGS['pose_order']]),op.world)
                np.testing.assert_array_equal(metadata['backward4x4'],expected)
    def test_09_error_restoration_and_reentrant_rejection(self):
        model,batch,histories=fixture();adapter=AgeStressIntervention(model,SETTINGS,op.normalize,op.world)
        with self.assertRaises(RuntimeError):
            with adapter.mode('joint_age4',batch,histories):raise RuntimeError('synthetic failure')
        self.assertEqual(adapter.settings,SETTINGS);self.assertFalse(adapter.active)
        for module in model.fusion_net:
            self.assertNotIn('forward',module.naive_communication.__dict__);self.assertFalse(module.naive_communication._forward_hooks)
        with torch.no_grad(),adapter.mode('zero_identity',batch,histories) as variant:
            with self.assertRaises(RuntimeError):
                with adapter.mode('joint_age2',batch,histories):pass
            op.infer(model,variant)
    def test_10_mismatched_history_metadata_rejected(self):
        model,batch,histories=fixture();adapter=AgeStressIntervention(model,SETTINGS,op.normalize,op.world)
        histories[3]['source_frame']=4
        with self.assertRaises(ValueError):
            with adapter.mode('joint_age3',batch,histories):pass
        histories[3]['source_frame']=3;histories[2]['receiver_id']='other'
        with self.assertRaises(ValueError):
            with adapter.mode('joint_age4',batch,histories):pass
        self.assertFalse(adapter.active)
    def test_11_completed_reference_wrong_seed_and_changed_ap_rejected(self):
        reference=reference_report();validate_stress(reference)
        report={k:v for k,v in reference.items() if k.endswith('_sha256')};report['results']={name:dict(ap30=.9,ap50=.8,ap70=.7) for name in SETTINGS['modes']}
        self.assertFalse(compare_stress(report,reference,True));report['results']['joint_age1']['ap70']=.6
        self.assertTrue(compare_stress(report,reference,True));reference['seed']=304
        with self.assertRaises(ValueError):validate_stress(reference)
    def test_12_nonmonotonic_results_and_correct_age0_contrast(self):
        rows={name:dict(ap70=.8) for name in SETTINGS['modes']};rows['pose_age0']['ap70']=.79;rows['joint_age4']['ap70']=.81
        result=describe(rows);self.assertGreater(result['groups']['joint_age4']['change_vs_native_pp'],0)
        self.assertAlmostEqual(result['groups']['joint_age4']['change_vs_pose_age0_pp'],2.)
        self.assertEqual(set(result['adjacent_age_changes_pp']),{'1','2','3','4'})

if __name__=='__main__':unittest.main(verbosity=2)
