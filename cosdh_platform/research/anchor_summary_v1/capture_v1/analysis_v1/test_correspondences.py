"""Validate offline geometry interpretation with synthetic original-function captures."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import analyze_correspondences as mod
from recorder import observed_call
import registration as reg
from anchors import encode_summary,decode_summary,encode_correction,decode_correction


def fixture(bias=(0.,0.)):
    rng=np.random.default_rng(31)
    xx,yy=np.meshgrid(np.linspace(-9,9,8),np.linspace(-9,9,5))
    physical=np.stack([xx.ravel(),yy.ravel()],axis=1)+rng.uniform(-.02,.02,(40,2))
    target=physical+np.array(bias)
    desc=rng.normal(size=(40,16));desc/=np.linalg.norm(desc,axis=1,keepdims=True)
    truth=reg.matrix([6,-3,np.deg2rad(8)])
    source=reg.project(physical,np.linalg.inv(truth))
    feedback=encode_summary(target,desc,receiver_id='B',frame=8,time_ms=800,feature_id='test')
    _,tx,td=decode_summary(feedback,receiver_id='B',frame=8,feature_id='test')
    output,a=observed_call(reg.register,source,desc,tx,td,truth)
    transform,audit=output
    response=encode_correction(audit['delta'],feedback,sender_id='A',receiver_id='B',frame=8)
    delta=decode_correction(response,feedback,sender_id='A',receiver_id='B',frame=8)
    applied=reg.matrix(delta)@truth
    a.update(receiver_raw_xy=target,receiver_raw_desc=desc,evaluation_only_clean_transform=truth,
        actual_decoded_corrected_transform=applied,actual_refit_inlier_mask=a['best'].copy())
    row=dict(initial_transform=truth.tolist(),decoded_delta=delta.tolist(),metric_before=mod.error(truth,truth),metric_after=mod.error(applied,truth))
    record=dict(context=dict(condition='clean_age0',frame=8,sender_id='A',receiver_id='B',lidar_range=[-30,-30,-3,30,30,2]),
        registration=audit,actual_original_final_fit_available=True,
        local_feature_geometry=dict(feature_shape=[2,64,75,75],voxel_size=[.4,.4,4],scatter_nx=150,scatter_ny=150))
    return a,record,row,feedback,response


class CorrespondenceTests(unittest.TestCase):
    def test_correct_correspondences_remain_small_under_true_pose(self):
        result,points=mod.inspect_arrays(*fixture(),feature_id='test')
        self.assertLess(result['true_pose_residual_fit_inliers']['rmse_m'],.008)
        self.assertLessEqual(result['receiver_coordinate_quantization_max_m'],np.sqrt(2)*.005+1e-12)
        self.assertEqual(result['nearest_geometry']['selected_is_not_geometric_nearest'],0)
        self.assertEqual(len(points),40)

    def test_biased_anchors_show_true_pose_residual_despite_good_fit(self):
        args=fixture((.25,-.15))
        result,_=mod.inspect_arrays(*args,feature_id='test')
        self.assertTrue(result['accepted'])
        self.assertGreater(result['true_pose_residual_fit_inliers']['rmse_m'],.28)
        self.assertGreater(result['true_pose_residual_fit_inliers']['directional_coherence'],.99)
        self.assertLess(result['applied_pose_residual_fit_inliers']['rmse_m'],.008)
        self.assertGreater(result['metric_after']['xy_m'],.28)
        self.assertEqual(result['nearest_geometry']['selected_is_not_geometric_nearest'],0)
        # Even nearest anchors may have view-dependent coordinate bias; nearest
        # proximity cannot be used as a ground-truth same-object label.

    def test_corrupted_actual_packet_is_rejected(self):
        a,r,row,feedback,response=fixture()
        damaged=bytearray(response);damaged[-6]^=1
        with self.assertRaisesRegex(ValueError,'CRC mismatch'):
            mod.inspect_arrays(a,r,row,feedback,bytes(damaged),'test')

    def test_wrong_recorded_true_error_is_rejected(self):
        a,r,row,f,p=fixture();row['metric_after']['xy_m']+=.01
        with self.assertRaisesRegex(ValueError,'Saved true error differs'):
            mod.inspect_arrays(a,r,row,f,p,'test')

    def test_wrong_match_indices_are_rejected(self):
        a,r,row,f,p=fixture();a['matches'][0,1]=500
        with self.assertRaisesRegex(ValueError,'Match index out of range'):
            mod.inspect_arrays(a,r,row,f,p,'test')

    def test_wrong_grid_extent_is_rejected(self):
        a,r,row,f,p=fixture();r['local_feature_geometry']['scatter_nx']=149
        with self.assertRaisesRegex(ValueError,'scatter extent differ'):
            mod.inspect_arrays(a,r,row,f,p,'test')

    def test_false_inlier_mask_cannot_reproduce_original_statistics(self):
        a,r,row,f,p=fixture();a['actual_refit_inlier_mask'][0]=False
        with self.assertRaisesRegex(ValueError,'Final refit count differs'):
            mod.inspect_arrays(a,r,row,f,p,'test')


if __name__=='__main__':unittest.main(verbosity=2)
