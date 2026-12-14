import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from corners import estimate,deduplicate
from corner_codec import encode,decode
from run_corners import analyze,fixed_pair_register,registration,sha
from test_shape import capture_fixture


def corner_points():
    t,z=np.meshgrid(np.linspace(.05,1.2,12),np.linspace(-.8,.8,8))
    return np.concatenate([np.column_stack([np.zeros(t.size),t.ravel(),z.ravel()]),np.column_stack([t.ravel(),np.zeros(t.size),z.ravel()])])


class CornerTests(unittest.TestCase):
    def test_known_two_vertical_planes_recover_intersection(self):
        p=corner_points();r=estimate(p,[.2,.2],303)
        self.assertTrue(r['valid'],r);self.assertLess(np.linalg.norm(r['xy']),.05)
        self.assertGreater(r['normal_determinant'],.9)

    def test_coordinate_equivariance_and_point_order(self):
        p=corner_points();a=estimate(p,[.2,.2],303);other=estimate(p[::-1],[.2,.2],303);self.assertEqual(a,other)
        angle=.4;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        moved=p.copy();moved[:,:2]=p[:,:2]@rotation.T+[2.,-3.];moved[:,2]+=1.
        b=estimate(moved,np.array([.2,.2])@rotation.T+[2.,-3.],303)
        self.assertTrue(b['valid'],b);self.assertLess(np.linalg.norm(np.asarray(b['xy'])-[2.,-3.]),.05)

    def test_single_wall_road_and_sparse_do_not_invent_corner(self):
        p=corner_points();self.assertFalse(estimate(p[:96],[.2,.2])['valid'])
        road=p.copy();road[:,2]=0;self.assertFalse(estimate(road,[.2,.2])['valid'])
        self.assertFalse(estimate(p[:5],[.2,.2])['valid'])

    def test_far_intersection_is_not_extrapolated_as_local_anchor(self):
        self.assertFalse(estimate(corner_points(),[1.2,1.2])['valid'])

    def test_deduplication_keeps_one_physical_corner(self):
        candidates=[dict(valid=True,xy=[0,0],condition_number=1.,plane_rmse_m=[.01,.01]),
                    dict(valid=True,xy=[.1,0],condition_number=2.,plane_rmse_m=[.01,.01]),
                    dict(valid=True,xy=[1.,1.],condition_number=1.,plane_rmse_m=[.01,.01])]
        old=copy.deepcopy(candidates);np.testing.assert_array_equal(deduplicate(candidates),[True,False,True]);self.assertEqual(candidates,old)

    def test_sparse_coordinate_codec_dependency_crc_and_byte_cost(self):
        xy=np.array([[1.234,-2.345],[99,99],[.005,.015]]);valid=np.array([True,False,True])
        packet=encode(b'AS',xy,valid,'position');q,flags=decode(packet,b'AS','position',3)
        np.testing.assert_array_equal(flags,valid);self.assertLessEqual(np.max(np.abs(q[valid]-xy[valid])),.00500000001)
        support=encode(b'AS',xy,valid,'support');self.assertGreater(len(packet),len(support))
        with self.assertRaises(ValueError):decode(packet,b'other','position',3)
        bad=bytearray(packet);bad[-1]^=1
        with self.assertRaises(ValueError):decode(bytes(bad),b'AS','position',3)

    def test_fixed_pair_registration_uses_same_indices_and_preserves_globals(self):
        x,y=np.meshgrid(np.arange(4)*2.,np.arange(4)*2.);xy=np.stack([x.ravel(),y.ravel()],axis=1);desc=np.eye(16);pairs=np.array([[i,i] for i in range(16)])
        initial=registration.matrix([.2,.1,.001]);old=registration.mutual_matches
        a=fixed_pair_register(xy,desc,xy,desc,initial,pairs,303);b=fixed_pair_register(xy+.1,desc,xy+.1,desc,initial,pairs,303)
        self.assertTrue(a['accepted']);self.assertTrue(b['accepted']);self.assertIs(old,registration.mutual_matches)
        empty=fixed_pair_register(xy,desc,xy,desc,initial,np.empty((0,2),dtype=int),303);self.assertFalse(empty['accepted'])

    def test_full_synthetic_data_and_no_evidence_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);capture_fixture(root);before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
            result,local,records=analyze(root)
            self.assertEqual(result['samples'],6);self.assertEqual(result['original_bitwise_verified_samples'],6)
            self.assertFalse(result['training']);self.assertFalse(result['AP_evaluated'])
            for r in records:self.assertEqual(r['modes']['corner_support']['used_pairs'],r['modes']['corner_position']['used_pairs'])
            self.assertEqual(before,{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main(verbosity=2)
