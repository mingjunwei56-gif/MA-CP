import copy
import sys
import types
import unittest
from pathlib import Path
import numpy as np
from run import cases
from pose_dataset import PoseErrorDataset

# Execute the original pure pose transform definition without importing the
# upstream optional GPU/geometry stack. No replacement transform implementation.
import ast
root=Path(__file__).resolve().parents[3]
tree=ast.parse((root/'CoSDH-main/opencood/utils/transformation_utils.py').read_text(encoding='utf8'))
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='x_to_world')
space={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'<original x_to_world>','exec'),space)
module=types.ModuleType('opencood.utils.transformation_utils');module.x_to_world=space['x_to_world']
sys.modules['opencood.utils.transformation_utils']=module

class Base:
    proj_first=False
    def __getitem__(self,i):return copy.deepcopy(self.item)
    def __len__(self):return 1
    def __init__(self):
        self.item={}
        for key,ids in [('ego',[1,2]),(2,[2,1])]:
            poses=np.array([[0,0,0,0,0,0] if x==1 else [10,3,0,0,0,0] for x in ids],float)
            self.item[key]=dict(cav_id_list=ids,lidar_poses=poses,pairwise_t_matrix=np.tile(np.eye(4),(2,2,1,1)),
                transformation_matrix=np.eye(4),transformation_matrix_clean=np.eye(4),voxels=np.ones((2,4)),gt=np.ones((3,7)))

class Tests(unittest.TestCase):
    def test_zero_preserves_values(self):
        b=Base();d=PoseErrorDataset(b,0,0,303);item=d[0]
        for k in b.item:
            for f in ('lidar_poses','pairwise_t_matrix','transformation_matrix','voxels','gt'):
                np.testing.assert_array_equal(item[k][f],b.item[k][f])
    def test_single_factors_and_consistent_transforms(self):
        for xy,yaw in ((.2,0),(0,.2)):
            b=Base();d=PoseErrorDataset(b,xy,yaw,303);item=d[0];e=d.audit[0]['remote_errors']['2']
            if xy==0:self.assertEqual((e['dx_m'],e['dy_m']),(0,0))
            if yaw==0:self.assertEqual(e['dyaw_deg'],0)
            np.testing.assert_array_equal(item['ego']['lidar_poses'][0],b.item['ego']['lidar_poses'][0])
            np.testing.assert_allclose(item['ego']['pairwise_t_matrix'][1,0],item[2]['transformation_matrix'])
            np.testing.assert_allclose(item['ego']['pairwise_t_matrix'][0,1]@item['ego']['pairwise_t_matrix'][1,0],np.eye(4),atol=1e-12)
            for k in b.item:
                for f in ('voxels','gt','transformation_matrix_clean'):np.testing.assert_array_equal(item[k][f],b.item[k][f])
    def test_repeatability_and_plan(self):
        a=PoseErrorDataset(Base(),.2,0,303);b=PoseErrorDataset(Base(),.2,0,303);a[0];b[0]
        self.assertEqual(a.audit,b.audit)
        self.assertEqual(len(cases('smoke')),5);self.assertEqual(len(cases('full')),33)
        self.assertTrue(all(xy==0 or yaw==0 for _,_,xy,yaw,_ in cases('full') if xy is not None))

if __name__=='__main__':unittest.main(verbosity=2)
