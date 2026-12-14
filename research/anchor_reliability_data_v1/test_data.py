"""Scene isolation, deterministic sampling and observable/label boundaries."""
import inspect
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sampling import inventory,make_plan
from sample_schema import observable_features,offline_labels,outcome
from registration import register,matrix
from collect_samples import sample_identifier,reference_api,ROOT


def scene(root,source,name,frames=20):
    for agent in ('10','2'):
        path=root/source/name/agent;path.mkdir(parents=True)
        for i in range(frames):
            (path/f'{i:06d}.yaml').write_text('',encoding='utf-8');(path/f'{i:06d}.pcd').write_bytes(b'fixture')
        (path/'000000_additional.yaml').write_text('',encoding='utf-8')


def fixture(root,train_scenes=6):
    for i in range(train_scenes):scene(root,'train',f'train_{i}')
    for i in range(2):scene(root,'validate',f'val_{i}')
    scene(root,'test','already_explored_test')


class DataTests(unittest.TestCase):
    def test_manifest_is_deterministic_scene_disjoint_and_excludes_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);a=make_plan(root);b=make_plan(root)
            self.assertEqual(a,b);self.assertEqual(a['base_frames'],64);self.assertEqual(a['observation_passes'],128)
            sets=[set(x) for x in a['selected_scenes'].values()]
            self.assertTrue(all(not sets[i]&sets[j] for i in range(3) for j in range(i)))
            self.assertFalse(a['official_test_sampled']);self.assertTrue(all(r['official_source']!='test' for r in a['samples']))
            self.assertTrue(all(r['reference_ego']=='10' for r in a['samples'])) # Original lexicographic order.
            self.assertTrue(all(r['scene_position']>=5 for r in a['samples']))

    def test_common_timestamps_follow_reference_index_without_interpolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root)
            (root/'train/train_0/2/000010.yaml').unlink()
            entry=next(x for x in inventory(root/'train')['scenes'] if x['scene_id']=='train_0')
            self.assertEqual(entry['reference_frames'],20)
            self.assertNotIn(10,entry['eligible_positions'])
            self.assertNotIn('000000_additional',entry['reference_keys'])

    def test_official_scene_overlap_rejects_instead_of_relabelling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);scene(root,'test','train_0')
            with self.assertRaisesRegex(ValueError,'Official scene split overlap'):make_plan(root)

    def test_insufficient_scenes_fail_without_silent_sampling_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root,train_scenes=5)
            with self.assertRaisesRegex(ValueError,'Not enough eligible'):make_plan(root)

    def test_selected_missing_pcd_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root);plan=make_plan(root);r=plan['samples'][0]
            (root/r['official_source']/r['scene_id']/r['agents'][0]/(r['timestamp_key']+'.pcd')).unlink()
            with self.assertRaises(FileNotFoundError):make_plan(root)

    def observations(self,count=25):
        x,y=np.meshgrid(np.linspace(-6,6,5),np.linspace(-6,6,5));sx=np.stack([x.ravel(),y.ravel()],axis=1)[:count]
        target=sx+[.2,-.1];rng=np.random.default_rng(5);desc=rng.normal(size=(count,16));desc/=np.linalg.norm(desc,axis=1,keepdims=True)
        initial=np.eye(4);_,audit=register(sx,desc,target,desc,initial)
        features,matches,spatial=observable_features(sx,desc,target,desc,initial,audit,[-20,-20,-3,20,20,2],303)
        return features,audit,initial

    def test_feature_function_has_no_gt_or_condition_inputs(self):
        self.assertEqual(list(inspect.signature(observable_features).parameters),['source_xy','source_desc','target_xy','target_desc','initial','audit','bounds','seed'])
        features,audit,initial=self.observations()
        self.assertFalse({'condition','injected_std','true_pose','scene_id','role','sample_id','offline_labels'}&set(features))
        self.assertTrue(all(v is None or type(v) in (int,float) for v in features.values()))
        old=dict(features);candidate=matrix(audit['proposed_delta'])@initial
        a=offline_labels(initial,candidate,candidate,np.eye(4))
        truth=np.eye(4);truth[0,3]=.2
        b=offline_labels(initial,candidate,candidate,truth)
        self.assertNotEqual(a,b);self.assertEqual(features,old)

    def test_sparse_candidate_is_missing_not_a_fabricated_success(self):
        features,audit,initial=self.observations(count=1)
        self.assertEqual(features['candidate_eligible'],0)
        self.assertIsNone(features['spatial_weighted_heldout_relative_gain'])
        self.assertIsNone(offline_labels(initial,initial,None,np.eye(4))['candidate_outcome'])

    def test_xy_yaw_tradeoffs_are_retained_as_mixed(self):
        before=dict(xy_m=1.,yaw_deg=.1);after=dict(xy_m=.5,yaw_deg=.2)
        self.assertEqual(outcome(before,after)['dominance'],'mixed')
        self.assertEqual(outcome(before,before)['dominance'],'neutral')
        self.assertEqual(outcome(before,dict(xy_m=.5,yaw_deg=.05))['dominance'],'joint_improvement')
        self.assertEqual(outcome(before,dict(xy_m=2.,yaw_deg=.2))['dominance'],'joint_harm')

    def test_case_sample_ids_differ_but_metadata_is_not_a_predictor(self):
        metadata=dict(scene_id='a',timestamp_key='000010',group_id='same_pair_group',sender_id='A',receiver_id='B')
        self.assertNotEqual(sample_identifier(metadata,'clean'),sample_identifier(metadata,'pose_mixture'))
        self.assertEqual(sample_identifier(metadata,'clean'),sample_identifier(dict(metadata),'clean'))

    def test_actual_reference_module_imports_use_correct_pilot_release(self):
        api=reference_api()
        self.assertEqual(api.pilot.ROOT,ROOT)
        self.assertEqual(api.pilot.HERE,Path(__file__).resolve().parent.parent/'anchor_summary_v1')
        self.assertEqual(api.pilot.extract.__module__,'run_geometry')
        self.assertIs(api.schema.observable_features,observable_features)


if __name__=='__main__':unittest.main(verbosity=2)
