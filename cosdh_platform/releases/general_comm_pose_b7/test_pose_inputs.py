import copy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from pose_dataset import PoseErrorDataset


def world(p):
    a=np.deg2rad(p[4]);m=np.eye(4);m[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
    m[:3,3]=p[:3];return m


class Data:
    proj_first=False
    def __len__(self):return 2
    def __getitem__(self,index):
        poses=np.array([[0.,0,0,0,0,0],[4.,1,0,0,0,0]])
        return {k:dict(cav_id_list=ids,lidar_poses=poses[rows].copy(),
            pairwise_t_matrix=np.tile(np.eye(4),(2,2,1,1)),
            transformation_matrix=np.eye(4),voxels=np.arange(4),gt=np.arange(7))
            for k,ids,rows in [('ego',['a','b'],[0,1]),('b',['b','a'],[1,0])]}


class PoseTests(unittest.TestCase):
    def test_seeded_pose_changes_preserve_inputs_and_consistent_transforms(self):
        mod=types.ModuleType('opencood.utils.transformation_utils');mod.x_to_world=world
        with patch.dict(sys.modules,{'opencood':types.ModuleType('opencood'),
              'opencood.utils':types.ModuleType('opencood.utils'),
              'opencood.utils.transformation_utils':mod}):
            base=Data();wrap=PoseErrorDataset(base,.2,.2,303)
            original=base[0];a=wrap[0];b=wrap[0]
            np.testing.assert_array_equal(a['ego']['lidar_poses'],b['ego']['lidar_poses'])
            np.testing.assert_array_equal(a['ego']['lidar_poses'][0],original['ego']['lidar_poses'][0])
            for key in a:
                for field in ('voxels','gt'):np.testing.assert_array_equal(a[key][field],original[key][field])
            np.testing.assert_allclose(a['ego']['pairwise_t_matrix'][1,0],a['b']['transformation_matrix'])
            np.testing.assert_array_equal(a['ego']['lidar_poses'][1],a['b']['lidar_poses'][0])
            zero=PoseErrorDataset(base,0,0,303)[0]
            np.testing.assert_array_equal(zero['ego']['lidar_poses'],original['ego']['lidar_poses'])


if __name__=='__main__':unittest.main()
