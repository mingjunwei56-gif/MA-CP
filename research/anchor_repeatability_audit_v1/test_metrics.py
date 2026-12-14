from pathlib import Path
import tempfile
import unittest
import numpy as np
from geometry_metrics import nearest_distances,local_pca,overlap,transform_xyz,neighborhood
from run_local import analyze,sha,stratum,SHAPE,original_consensus,registration
from test_shape import capture_fixture as original_fixture
import json
import sys


def capture_fixture(root):
    original_fixture(root);ref=root/'reproduced_pilot'
    rows=[json.loads(s) for s in (ref/'observables.jsonl').read_text(encoding='utf-8').splitlines()]
    for r in rows:r['features']['inliers']=16
    (ref/'observables.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    schema=json.loads((ref/'feature_schema.json').read_text(encoding='utf-8'));schema['allowed_feature_names'].append('inliers')
    (ref/'feature_schema.json').write_text(json.dumps(schema),encoding='utf-8')
    result=json.loads((ref/'result.json').read_text(encoding='utf-8'))
    for n in ('observables.jsonl','feature_schema.json'):result['files_sha256'][n]=sha(ref/n)
    (ref/'result.json').write_text(json.dumps(result),encoding='utf-8')


class MetricTests(unittest.TestCase):
    def test_consensus_replay_ignores_truth_and_restores_profiler(self):
        x,y=np.meshgrid(np.arange(4)*2.,np.arange(4)*2.);xy=np.stack([x.ravel(),y.ravel()],axis=1);desc=np.eye(16)
        initial=registration.matrix([.2,.1,.002]);matches=registration.mutual_matches(xy,desc,xy,desc,initial,registration.SETTINGS)
        old=dict(source_xy=xy,source_desc=desc,receiver_xy=xy,receiver_desc=desc,initial=initial,matches=matches,truth='never read')
        before=sys.getprofile();audit,mask=original_consensus(old,303);self.assertIs(sys.getprofile(),before)
        self.assertTrue(audit['accepted']);self.assertEqual(int(mask.sum()),16)
        old['truth']='changed';other,mask2=original_consensus(old,303);self.assertEqual(audit,other);np.testing.assert_array_equal(mask,mask2)

    def test_nearest_distances_known_geometry_and_blocking(self):
        a=np.array([[0.,0.,0.],[2.,0.,0.],[4.,0.,0.]]);b=np.array([[1.,0.,0.],[4.,0.,0.]])
        da,db=nearest_distances(a,b,block=1)
        np.testing.assert_allclose(da,[1.,1.,0.]);np.testing.assert_allclose(db,[1.,0.])
        np.testing.assert_allclose(nearest_distances(a[::-1],b[::-1])[0],da[::-1])

    def test_rigid_transform_recovers_overlap(self):
        p=np.array([[0.,0.,0.],[1.,0.,.2],[2.,1.,.3]])
        t=np.array([[0.,-1.,0.,2.],[1.,0.,0.,3.],[0.,0.,1.,4.],[0.,0.,0.,1.]])
        a=transform_xyz(p,t);expected=np.array([[2.,3.,4.],[2.,4.,4.2],[1.,5.,4.3]])
        np.testing.assert_allclose(a,expected);self.assertEqual(overlap(a,expected)['symmetric_coverage']['0.2'],1.)

    def test_empty_is_unavailable_not_zero_error_or_success(self):
        r=overlap(np.zeros((0,3)),np.zeros((2,3)))
        self.assertFalse(r['available']);self.assertNotIn('symmetric_coverage',r)
        self.assertFalse(local_pca(np.zeros((5,3)))['available'])

    def test_pca_ground_and_vertical_wall_known_normals(self):
        x,y=np.meshgrid(np.arange(-2,3),np.arange(-2,3));flat=np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)])
        r=local_pca(flat);self.assertAlmostEqual(r['abs_normal_z'],1.);self.assertAlmostEqual(r['horizontal_normal_energy'],0.)
        wall=flat[:,[2,0,1]];r=local_pca(wall)
        self.assertAlmostEqual(r['abs_normal_z'],0.);self.assertAlmostEqual(r['horizontal_normal_energy'],1.)

    def test_same_background_overlap_is_not_anchor_identity(self):
        x,y=np.meshgrid(np.arange(4),np.arange(4));background=np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)])
        # Identical visible plane gives perfect geometry overlap regardless of
        # which two semantic anchors were picked on that plane.
        self.assertEqual(overlap(background,background)['symmetric_coverage']['0.4'],1.)
        self.assertEqual(stratum(.5),'0.4_to_0.8')

    def test_core_crop_and_fixed_support_order(self):
        patch=dict(anchor_xy=np.array([[0.,0.],[1.,0.]]),supported_indices=np.array([1,0]),xyz=np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]),
            patch_indptr=np.array([0,3,6]),patch_indices=np.array([0,1,2,0,1,2]))
        np.testing.assert_array_equal(neighborhood(patch,0,.8),[[1.,0.,0.]])
        np.testing.assert_array_equal(neighborhood(patch,1,.8),[[0.,0.,0.]])

    def test_full_synthetic_pipeline_clean_only_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);capture_fixture(root);before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
            result,rows=analyze(root)
            self.assertEqual(result['clean_agent_frames'],3);self.assertEqual(result['matched_pairs'],48)
            self.assertFalse(result['new_registration']);self.assertFalse(result['AP_evaluated']);self.assertFalse(result['training'])
            for radius,r in result['overall']['radii'].items():self.assertEqual(r['pair_weighted_symmetric_coverage']['0.4']['mean'],1.)
            self.assertEqual(before,{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()})

    def test_corrupted_capture_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);capture_fixture(root);(root/'geometry_index.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError,'hash differs'):analyze(root)


if __name__=='__main__':unittest.main(verbosity=2)
