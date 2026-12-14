"""Offline signed-bias algebra and support integrity tests; no real conclusions."""
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import analyze_positions as mod


class PositionAnalysisTests(unittest.TestCase):
    def test_rotated_local_shifts_are_compared_in_receiver_frame(self):
        source=np.array([[1.,0.],[3.,0.]])
        target=np.array([[0.,1.],[0.,3.]])
        grounded_source=source+[1,0];grounded_target=target+[0,2]
        truth=np.array([[0,-1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]],dtype=float)
        matches=np.array([[0,0],[1,1]]);mask=np.array([True,False])
        result=mod.relative_grounding_shift(source,grounded_source,target,grounded_target,matches,mask,truth)
        self.assertEqual(result['count'],1)
        self.assertAlmostEqual(result['mean_dx_m'],0);self.assertAlmostEqual(result['mean_dy_m'],1)
        self.assertAlmostEqual(result['directional_coherence'],1)

    def test_signed_bias_distinguishes_consistent_and_cancelling_errors(self):
        consistent=mod.bias_summary([[1,0],[1,0]])
        cancelling=mod.bias_summary([[1,0],[-1,0]])
        self.assertEqual(consistent['directional_coherence'],1)
        self.assertEqual(cancelling['directional_coherence'],0)
        self.assertEqual(cancelling['mean_vector_norm_m'],0)
        self.assertIsNone(mod.bias_summary([])['mean_dx_m'])

    def test_support_loss_inside_other_grid_is_not_global_count_fraction(self):
        xy=np.array([[1,1],[5,5],[12,2]],dtype=float)
        result=mod.coverage(xy,np.array([0,2]),np.eye(4),[0,0,-1,10,10,1])
        self.assertEqual(result['retained_count'],2)
        self.assertEqual(result['base_inside_other_range'],2)
        self.assertEqual(result['retained_inside_other_range'],1)
        self.assertEqual(result['range_overlap_retention_fraction'],.5)

    def test_empty_coverage_is_unknown_rather_than_zero_recall(self):
        result=mod.coverage(np.empty((0,2)),np.empty(0,dtype=int),np.eye(4),[0,0,-1,10,10,1])
        self.assertIsNone(result['range_overlap_retention_fraction'])

    def support_fixture(self,folder,corrupt=False):
        base=np.array([[0.,0.],[1.,1.]])
        d=np.eye(16)[:2];keep=np.array([1])
        stream=BytesIO()
        np.savez_compressed(stream,base_xy=base,base_descriptors=d,base_indices=keep,
            original_xy=base[keep]+(1 if corrupt else 0),descriptors=d[keep],geometry_xyz=np.array([[1.1,1.1,.2]]),geometry_xy=np.array([[1.1,1.1]]))
        with ZipFile(folder/'geometry_support.zip','w') as archive:archive.writestr('000000.npz',stream.getvalue())
        row=dict(condition='clean_age0',frame=5,agent_id='A',arrays_member='000000.npz',base_count=2,supported_count=1)
        (folder/'geometry_support.jsonl').write_text(json.dumps(row)+'\n',encoding='utf-8')

    def test_support_archive_preserves_original_indices_and_descriptors(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.support_fixture(folder)
            result=mod.support_records(folder)
            np.testing.assert_array_equal(result[('clean_age0',5,'A')][1]['base_indices'],[1])

    def test_changed_supported_value_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.support_fixture(folder,corrupt=True)
            with self.assertRaisesRegex(ValueError,'Supported values differ'):mod.support_records(folder)


if __name__=='__main__':unittest.main(verbosity=2)
