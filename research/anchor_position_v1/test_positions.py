"""Observed-point extraction, controlled subsets and read-only adaptation tests."""
from pathlib import Path
import json
from types import SimpleNamespace
import sys
import tempfile
import unittest

import numpy as np
import torch

from positions import representatives,ground
from position_adapter import PositionAdapter
from run_positions import verify_support,position_context,capture_context,summarize_capture

PARENT=Path(__file__).resolve().parent.parent/'anchor_summary_v1'
sys.path.insert(0,str(PARENT))
from anchors import encode_summary,decode_summary
from anchors import encode_correction,decode_correction
import registration as reg
import run_geometry as original_pilot
sys.path.insert(0,str(PARENT/'capture_v1'))
from recorder import CaptureAdapter

BOUNDS=[-4,-4,-3,4,4,1]
VOXEL=[.4,.4,4]


def voxels():
    points=[];counts=[];coords=[]
    for agent in (0,1):
        for x,y in ((.1,.1),(2.1,2.1)):
            valid=np.array([[x,y,-.8,1],[x+.1,y+.1,-.2,1]],dtype=np.float32)
            padded=np.full((4,4),1e5,dtype=np.float32);padded[:2]=valid
            xyz=np.floor((valid[0,:3]-np.array(BOUNDS[:3]))/VOXEL).astype(np.int32)
            points.append(padded);counts.append(2);coords.append([agent,*xyz[::-1]])
    return np.array(points),np.array(counts,dtype=np.int32),np.array(coords,dtype=np.int32)


class PositionTests(unittest.TestCase):
    def test_original_valid_XYZ_only_padding_and_other_agent_excluded(self):
        f,n,c=voxels();old=f.copy()
        xyz,rows,slots=representatives(f,n,c,0,VOXEL,BOUNDS)
        np.testing.assert_allclose(xyz,[[.2,.2,-.2],[2.2,2.2,-.2]],atol=1e-6)
        np.testing.assert_array_equal(rows,[0,1]);np.testing.assert_array_equal(slots,[1,1])
        np.testing.assert_array_equal(f,old)

    def test_ground_height_count_and_no_candidate_are_explicit(self):
        f,n,c=voxels();f[0,:2,2]=-1.5;n[1]=1
        xyz,rows,slots=representatives(f,n,c,0,VOXEL,BOUNDS)
        self.assertEqual(xyz.shape,(0,3))
        desc=np.ones((2,16))/4
        selected=ground(np.zeros((2,2)),desc,xyz,rows,slots)
        self.assertEqual(selected['geometry_xy'].shape,(0,2));self.assertEqual(selected['descriptors'].shape,(0,16))

    def test_supported_control_and_geometry_share_exact_indices_descriptors(self):
        desc=np.arange(48,dtype=float).reshape(3,16)
        selected=ground(np.array([[0,0],[.1,0],[3,3]]),desc,np.array([[.2,0,.5]]),np.array([7]),np.array([2]))
        np.testing.assert_array_equal(selected['base_indices'],[0])
        np.testing.assert_array_equal(selected['descriptors'],desc[[0]])
        np.testing.assert_array_equal(selected['original_xy'],[[0,0]])
        np.testing.assert_array_equal(selected['geometry_xy'],[[.2,0]])
        np.testing.assert_array_equal(selected['selected_voxel_rows'],[7])

    def test_geometric_ties_are_independent_of_voxel_enumeration(self):
        xy=np.array([[0.,0.]]);desc=np.ones((1,16))/4
        p=np.array([[.2,0,.5],[-.2,0,.5]])
        a=ground(xy,desc,p,np.array([0,1]),np.array([0,0]))
        b=ground(xy,desc,p[::-1],np.array([1,0]),np.array([0,0]))
        np.testing.assert_array_equal(a['geometry_xy'],b['geometry_xy'])

    def test_outside_voxel_and_bad_valid_point_fail_loudly(self):
        f,n,c=voxels();c[0,3]+=5
        with self.assertRaisesRegex(ValueError,'outside its voxel'):representatives(f,n,c,0,VOXEL,BOUNDS)
        f,n,c=voxels();f[0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'Non-finite'):representatives(f,n,c,0,VOXEL,BOUNDS)

    def run_adapter(self,out,method):
        f,n,c=voxels()
        features=np.zeros((2,16,20,20),dtype=np.float32)
        base_xy=np.array([[.1,.1],[2.1,2.1],[-3,-3]],dtype=float)
        desc=np.eye(16)[:3]
        original=dict(extract=lambda model,batch:features,propose=lambda *a,**k:(base_xy.copy(),desc.copy()),
            encode_summary=encode_summary,decode_summary=decode_summary,save=lambda *a:None)
        pilot=SimpleNamespace(**original)
        data=dict(voxel_features=torch.from_numpy(f.copy()),voxel_num_points=torch.from_numpy(n.copy()),voxel_coords=torch.from_numpy(c.copy()))
        batch={'ego':{'processed_lidar':data}}
        before={k:v.clone() for k,v in data.items()}
        context=lambda:dict(condition='clean_age0',frame=5,ids=['A','B'],bounds=BOUNDS)
        adapter=PositionAdapter(pilot,method,out,context)
        with adapter.installed():
            self.assertIs(pilot.extract(SimpleNamespace(voxel_size=VOXEL),batch),features)
            a=pilot.propose(features[0],BOUNDS);b=pilot.propose(features[1],BOUNDS)
            blob=pilot.encode_summary(*a,receiver_id='A',frame=5,time_ms=500,feature_id='test')
            _,qx,qd=pilot.decode_summary(blob,receiver_id='A',frame=5,feature_id='test')
        for name,function in original.items():self.assertIs(getattr(pilot,name),function)
        for key,value in data.items():self.assertTrue(torch.equal(before[key],value))
        if method=='bev_reference':np.testing.assert_array_equal(a[0],base_xy)
        else:self.assertEqual(len(a[0]),2)
        return a,blob,qx,qd

    def test_three_method_adapter_preserves_inputs_and_matches_control_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            outputs={}
            for method in ('bev_reference','bev_supported','geometry_position'):
                folder=root/method;folder.mkdir();outputs[method]=self.run_adapter(folder,method)
            control,geom=outputs['bev_supported'],outputs['geometry_position']
            np.testing.assert_array_equal(control[0][1],geom[0][1])
            np.testing.assert_array_equal(control[3],geom[3])
            self.assertEqual(len(control[1]),len(geom[1]))
            self.assertFalse(np.array_equal(control[2],geom[2]))
            self.assertEqual(verify_support(root/'bev_supported',root/'geometry_position'),2)

    def test_bindings_restore_on_downstream_failure(self):
        original={k:(lambda *a,**kw:None) for k in ('extract','propose','encode_summary','decode_summary','save')}
        pilot=SimpleNamespace(**original)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                with PositionAdapter(pilot,'geometry_position',Path(tmp),lambda:{}).installed():raise RuntimeError('downstream')
        for key,function in original.items():self.assertIs(getattr(pilot,key),function)

    def test_nested_position_and_capture_adapters_use_same_runtime_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            f,n,c=voxels();feature=np.zeros((2,16,20,20),dtype=np.float32)
            base_xy=np.array([[.1,.1],[2.1,2.1]]);desc=np.eye(16)[:2]
            save=lambda path,value:Path(path).write_text(json.dumps(value),encoding='utf-8')
            pilot=SimpleNamespace(extract=lambda *args:feature,propose=lambda *args:(base_xy.copy(),desc.copy()),
                encode_summary=encode_summary,decode_summary=decode_summary,save=save,register=reg.register,
                encode_correction=encode_correction,pose_error=original_pilot.pose_error)
            def fake_main():
                condition='clean_age0';index=5;bounds=BOUNDS;ids=['A','B']
                batch={'ego':{'cav_id_list':ids,'processed_lidar':dict(voxel_features=torch.from_numpy(f),voxel_num_points=torch.from_numpy(n),voxel_coords=torch.from_numpy(c))}}
                model=SimpleNamespace(voxel_size=VOXEL,scatter=SimpleNamespace(nx=20,ny=20))
                features=pilot.extract(model,batch)
                local=[pilot.propose(x,bounds) for x in features]
                blob=pilot.encode_summary(*local[0],receiver_id=ids[0],frame=index,time_ms=500,feature_id='test')
                _,tx,td=pilot.decode_summary(blob,receiver_id=ids[0],frame=index,feature_id='test')
                for agent in (1,):
                    initial=np.eye(4)
                    _,audit=pilot.register(*local[agent],tx,td,initial)
                    response=pilot.encode_correction(audit['delta'],blob,sender_id=ids[agent],receiver_id=ids[0],frame=index)
                    delta=decode_correction(response,blob,sender_id=ids[agent],receiver_id=ids[0],frame=index)
                    pilot.pose_error(initial,np.eye(4));pilot.pose_error(reg.matrix(delta)@initial,np.eye(4))
                pilot.save(out/'result.json',dict(results={condition:dict(unicast_summary_bytes=len(blob),returned_correction_bytes=len(response),checked_agent_frames=1)}))
            pilot.main=fake_main
            original_functions={k:getattr(pilot,k) for k in ('extract','propose','register','pose_error','encode_summary')}
            with PositionAdapter(pilot,'geometry_position',out,lambda:position_context(pilot)).installed():
                capture=CaptureAdapter(pilot,out,lambda frame:capture_context(pilot,frame))
                with capture.installed():pilot.main()
            self.assertEqual(capture.count,1)
            summary=summarize_capture(out)['clean_age0']
            self.assertEqual(summary['mean_local_anchor_count'],2)
            self.assertLess(summary['median_true_pose_all_anchor_nearest_m'],1e-6)
            for key,function in original_functions.items():self.assertIs(getattr(pilot,key),function)


if __name__=='__main__':unittest.main(verbosity=2)
