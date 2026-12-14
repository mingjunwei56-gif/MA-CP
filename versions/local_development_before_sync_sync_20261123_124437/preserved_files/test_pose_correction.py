"""CPU test: synchronized feature/late transforms and protected observations."""
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from pose_correction import apply_relative_transforms, PoseCorrection, original_link_keys


class TransformTests(unittest.TestCase):
    def test_range_gate_uses_original_ego_list_not_other_agents_lists(self):
        batch={'ego':{'cav_id_list':['e','a']},
               'a':{'cav_id_list':['a','e','b']},
               'b':{'cav_id_list':['b','a']}}
        self.assertEqual(original_link_keys(batch),{'ego','a'})

    def test_common_frame_pairwise_and_protected_data(self):
        def world(pose):
            t=np.eye(4);c,s=np.cos(np.deg2rad(pose[4])),np.sin(np.deg2rad(pose[4]))
            t[:2,:2]=[[c,-s],[s,c]];t[:3,3]=pose[:3];return t
        modules={'opencood':types.ModuleType('opencood'),
                 'opencood.utils':types.ModuleType('opencood.utils'),
                 'opencood.utils.transformation_utils':types.ModuleType('opencood.utils.transformation_utils')}
        modules['opencood.utils.transformation_utils'].x_to_world=world
        eye=np.eye(4);a=world([5,2,0,0,15,0]);b=world([-3,1,0,0,-20,0])
        transforms={'ego':eye,'a':a,'b':b}
        batch={}
        gt=object();voxels=object();clean=torch.eye(4)
        for key in transforms:
            own='e' if key=='ego' else key
            ids=[own]+[v for v in ['e','a','b'] if v!=own]
            batch[key]=dict(cav_id_list=ids,transformation_matrix=torch.eye(4),
                            pairwise_t_matrix=torch.eye(4).repeat(1,3,3,1,1),
                            lidar_pose=torch.zeros(3,6),transformation_matrix_clean=clean,
                            object_bbx_center=gt,processed_lidar=voxels)
        batch['ego']['lidar_pose'][0]=torch.tensor([10,20,0,0,30,0])
        with patch.dict(sys.modules,modules):result=apply_relative_transforms(batch,transforms)
        mapping={'e':'ego','a':'a','b':'b'}
        for key,c in result.items():
            np.testing.assert_allclose(c['transformation_matrix'],transforms[key],atol=1e-6)
            for i,src in enumerate(c['cav_id_list']):
                for j,dst in enumerate(c['cav_id_list']):
                    expected=np.linalg.solve(transforms[mapping[dst]],transforms[mapping[src]])
                    np.testing.assert_allclose(c['pairwise_t_matrix'][0,i,j],expected,atol=1e-6)
            self.assertIs(c['transformation_matrix_clean'],clean)
            self.assertIs(c['object_bbx_center'],gt)
            self.assertIs(c['processed_lidar'],voxels)
        # Both paths agree: ego->sender feature sampling is inverse late transform.
        for key in ('a','b'):
            slot=result['ego']['cav_id_list'].index(key)
            product=result['ego']['pairwise_t_matrix'][0,0,slot]@result[key]['transformation_matrix']
            np.testing.assert_allclose(product,np.eye(4),atol=1e-6)

    def test_identity_does_not_access_labels_or_pose(self):
        adapter=PoseCorrection('identity',None);batch={'untouched':object()}
        self.assertIs(adapter.apply(batch,None,None,0),batch)
        self.assertEqual(adapter.audit[0]['accepted_agents'],0)


if __name__=='__main__':unittest.main()
