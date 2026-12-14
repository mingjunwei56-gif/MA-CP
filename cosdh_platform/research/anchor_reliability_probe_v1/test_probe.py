"""Train/holdout separation and systematic-bias limitations, not tuned thresholds."""
import inspect
import unittest
import numpy as np

from spatial_probe import probe,spatial_blocks,train_candidate
from registration import register,matrix


def grid():
    x,y=np.meshgrid(np.linspace(-12,12,8),np.linspace(-12,12,8))
    return np.stack([x.ravel(),y.ravel()],axis=1)


class ProbeTests(unittest.TestCase):
    def test_blocks_partition_pairs_without_overlap(self):
        source=grid();target=source+[.3,-.2]
        result=probe(source,target,np.eye(4))
        held=[]
        for fold in result['folds']:
            self.assertFalse(set(fold['train_indices'])&set(fold['held_indices']))
            self.assertEqual(set(fold['train_indices'])|set(fold['held_indices']),set(range(len(source))))
            held+=fold['held_indices']
        self.assertEqual(sorted(held),list(range(len(source))))
        self.assertEqual(result['heldout_pair_fraction'],1.)

    def test_heldout_targets_do_not_change_training_proposal(self):
        source=grid();target=source+[.3,-.2]
        original=probe(source,target,np.eye(4));changed=target.copy()
        held=original['folds'][0]['held_indices'];changed[held]+=[20,10]
        altered=probe(source,changed,np.eye(4))
        self.assertEqual(original['folds'][0]['training'],altered['folds'][0]['training'])
        self.assertNotEqual(original['folds'][0]['heldout_loss_before'],altered['folds'][0]['heldout_loss_before'])

    def test_full_training_candidate_matches_original_consensus_implementation(self):
        source=grid();true_delta=[.3,-.2,np.deg2rad(.4)]
        transform=matrix(true_delta);target=source@transform[:2,:2].T+transform[:2,3]
        rng=np.random.default_rng(10);desc=rng.normal(size=(len(source),16));desc/=np.linalg.norm(desc,axis=1,keepdims=True)
        original,audit=register(source,desc,target,desc,np.eye(4),seed=303)
        candidate=train_candidate(source,target,303)
        self.assertTrue(candidate['available']);self.assertTrue(candidate['train_passed_original_gate'])
        np.testing.assert_array_equal(matrix(candidate['delta']),original)
        self.assertEqual(candidate['inliers'],audit['inliers'])

    def test_shared_anchor_bias_can_pass_every_holdout_and_still_be_wrong(self):
        source=grid();observed_target=source+[.3,-.2]
        # Physical true pose is identity, but all target anchors share bias.
        # The probe never receives that truth and cannot distinguish the bias.
        result=probe(source,observed_target,np.eye(4))
        self.assertEqual(result['available_folds'],4)
        self.assertGreater(result['weighted_heldout_relative_gain'],.99)
        self.assertEqual(result['positive_heldout_fold_fraction'],1.)
        self.assertLess(result['source_origin_update_std_m'],1e-10)
        for fold in result['folds']:
            self.assertGreater(np.linalg.norm(fold['training']['delta'][:2]),.35)

    def test_insufficient_spatial_support_is_unknown_not_high_confidence(self):
        source=np.array([[0.,0.],[1.,0.],[0.,1.]])
        result=probe(source,source,np.eye(4))
        self.assertEqual(result['available_folds'],0)
        self.assertIsNone(result['weighted_heldout_relative_gain'])
        self.assertIsNone(result['source_origin_update_std_m'])

    def test_no_truth_inputs_and_no_mutation(self):
        self.assertEqual(list(inspect.signature(probe).parameters),['source_xy','target_xy','initial','seed'])
        source=grid();target=source+[.3,-.2];initial=np.eye(4)
        before=[a.copy() for a in (source,target,initial)]
        first=probe(source,target,initial);second=probe(source,target,initial)
        self.assertEqual(first,second)
        for a,b in zip((source,target,initial),before):np.testing.assert_array_equal(a,b)


if __name__=='__main__':unittest.main(verbosity=2)
