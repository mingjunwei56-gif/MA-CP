import copy
from collections import OrderedDict
import unittest
import numpy as np
from age_dataset import AgeDataset,common_indices
from run import cases


class Base:
    train=False;proj_first=False;params={};len_record=[8,16]
    scenario_database={0:{},1:{}}
    def __len__(self):return 16
    def return_timestamp_key(self,db,i):return str(i)
    def retrieve_base_data(self,i):
        return OrderedDict((a,dict(ego=a==1,frame=i,params={'pose_frame':i},lidar_np=np.array([i,a]))) for a in (1,2,3))
    def get_item_test(self,raw,i):
        return OrderedDict(('ego' if a==1 else a,dict(frame=r['frame'],lidar=r['lidar_np'].copy(),
            cav_id_list=list(raw),object_bbx_center=np.array([r['frame']]),object_bbx_mask=np.array([1]),
            object_ids=[r['frame']],label_dict={'gt':r['frame']})) for a,r in raw.items())
    def __getitem__(self,i):return self.get_item_test(self.retrieve_base_data(i),i)


class Tests(unittest.TestCase):
    def test_common_selection(self):
        self.assertEqual(common_indices([8,16],5),[5,6,7,13,14,15])
        self.assertEqual(common_indices([2,5],5),[])
        self.assertEqual(len(cases('full')),7)
    def test_zero_path(self):
        b=Base();d=AgeDataset(b,0);r=d[5];expected=b[5]
        for k in r:np.testing.assert_array_equal(r[k]['lidar'],expected[k]['lidar'])
        self.assertEqual(d.audit[0]['history_frame'],5)
    def test_history_remote_and_current_ego_gt(self):
        for delay in (1,2,3,5):
            b=Base();d=AgeDataset(b,delay);r=d[13]
            self.assertEqual(r['ego']['frame'],13)
            self.assertEqual(r[2]['frame'],13-delay)
            self.assertEqual(r[3]['frame'],13-delay)
            np.testing.assert_array_equal(r['ego']['object_bbx_center'],[13])
            np.testing.assert_array_equal(r['ego']['lidar'],[13,1])
            self.assertEqual(d.audit[0]['history_frame'],13-delay)
            self.assertEqual(d.audit[0]['scene'],1)
    def test_cross_scene_rejected(self):
        with self.assertRaises(AssertionError):AgeDataset(Base(),1)[8]


if __name__=='__main__':unittest.main(verbosity=2)
