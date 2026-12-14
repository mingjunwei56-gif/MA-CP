"""CPU integration tests against original CARLA transform and BEV normalizer."""
import ast
from collections import OrderedDict
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
import numpy as np
import torch
from pose6_dataset import SixJointDataset,OriginalJointDataset,joint,tree_hash,affine,checked_std,reference
from plan import AXES,case_plan,stage_plan
from analysis import validate,prior_check
from se3_release import HERE,read,save

SETTINGS=read(HERE/'settings.json')
source=HERE.parents[2]/'CoSDH-main/opencood/utils/transformation_utils.py'
nodes=[n for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name in ('x_to_world','normalize_pairwise_tfm')]
space=dict(np=np,torch=torch);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),space)
world=space['x_to_world'];transform_module=ModuleType('opencood.utils.transformation_utils')
for name in ('x_to_world','normalize_pairwise_tfm'):setattr(transform_module,name,space[name])


def std(**kwargs):return {k:float(kwargs.get(k,0)) for k in AXES}
def reseed():random.seed(303);np.random.seed(303);torch.manual_seed(303)


class Base:
    train=False;proj_first=False;len_record=[8,16];scenario_database={0:{},1:{}};confidence_beta=.9;confidence_threshold=.3
    params={'noise_setting':{'add_noise':False},'comm_range':50.,'model':{'args':{'point_pillar_scatter':{'grid_size':[704,192,1]},'voxel_size':[.4,.4,4.]}}}
    def __init__(self,tilt=False):self.tilt=tilt
    def __len__(self):return 16
    def return_timestamp_key(self,database,index):return f'{index*2:06d}'
    def retrieve_base_data(self,index):
        output=OrderedDict()
        for agent in (1,2,3):
            pose=np.array([index*.1 if agent==1 else 10.*agent+index*.1,agent*.2,0.,0.,0.,0.])
            if self.tilt:pose[2:]=[.4*agent,2.*agent,3.*agent,-1.*agent]
            output[agent]=dict(ego=agent==1,frame=index,params={'lidar_pose':pose.copy(),'lidar_pose_clean':pose.copy()},lidar_np=np.array([[index,agent,v,1.] for v in range(4)]))
        return output
    def get_item_test(self,raw,index):
        output=OrderedDict();main=next(iter(raw))
        for agent,content in raw.items():
            ids=[agent]+[a for a in raw if a!=agent];poses=np.stack([raw[a]['params']['lidar_pose'] for a in ids]);matrices={a:world(raw[a]['params']['lidar_pose']) for a in ids}
            pair=np.stack([np.stack([np.linalg.solve(matrices[d],matrices[s]) for d in ids]) for s in ids])
            features=np.vstack([raw[a]['lidar_np'][np.random.permutation(4)] for a in ids]);relative=np.linalg.solve(matrices[main],matrices[agent])
            output['ego' if agent==main else agent]=dict(cav_id_list=ids,lidar_poses=poses.copy(),lidar_poses_clean=poses.copy(),pairwise_t_matrix=pair,
                transformation_matrix=relative.copy(),transformation_matrix_clean=relative.copy(),processed_lidar={'voxel_features':features},
                object_bbx_center=np.array([content['frame']]),object_bbx_mask=np.ones(1),object_ids=[content['frame']],label_dict={'gt':content['frame']},observation_frame=content['frame'])
        return output
    def __getitem__(self,index):return self.get_item_test(self.retrieve_base_data(index),index)


def item(age=0,tilt=False,**kwargs):
    reseed();dataset=SixJointDataset(Base(tilt),age,std(**kwargs),303)
    with patch.dict(sys.modules,{'opencood.utils.transformation_utils':transform_module}):result=dataset[13]
    return dataset,result


class Tests(unittest.TestCase):
    def test_plan_axes_levels_common_frames_and_one_seed(self):
        rows=case_plan(SETTINGS);self.assertEqual(len(rows),28);self.assertEqual(len(stage_plan(SETTINGS,'smoke')),11);self.assertEqual(SETTINGS['seed'],303)
        for axis in ('z','roll','pitch'):self.assertEqual([c['std'][axis] for c in rows if c['name'].startswith(axis+'_')],SETTINGS['levels'])
        self.assertEqual(joint.common_indices([8,16],5),[5,6,7,13,14,15])
    def test_zero_identity_both_ages(self):
        for age in (0,1):
            reseed();expected=joint.AgeDataset(Base(True),age)[13];_,actual=item(age,True)
            self.assertEqual(tree_hash(expected),tree_hash(actual))
    def test_planar_exact_legacy_both_ages_and_tilted_poses(self):
        for age in (0,1):
            for tilt in (False,True):
                reseed();old=OriginalJointDataset(Base(tilt),age,.2,.5,303)
                with patch.dict(sys.modules,{'opencood.utils.transformation_utils':transform_module}):expected=old[13]
                _,actual=item(age,tilt,x=.2,y=.2,yaw=.5);self.assertEqual(tree_hash(expected),tree_hash(actual))
    def test_each_axis_only_and_pose_order(self):
        for axis in AXES:
            dataset,result=item(**{axis:.5});noise=dataset.audit[0]['pose']['remote_errors']['2'];difference=result[2]['lidar_poses'][0]-result[2]['lidar_poses_clean'][0]
            slot=AXES.index(axis);self.assertNotEqual(difference[slot],0)
            np.testing.assert_array_equal(difference[[i for i in range(6) if i!=slot]],0)
            self.assertEqual(sum(v!=0 for v in noise.values()),1)
    def test_ego_GT_voxels_links_unchanged_and_historical_inputs(self):
        for age in (0,1):
            clean,_=item(age);noisy,result=item(age,x=.2,y=.2,z=.2,roll=.5,yaw=.5,pitch=.5)
            for key in ('fixed_inputs_sha256','clean_links_sha256'):self.assertEqual(clean.audit[0][key],noisy.audit[0][key])
            self.assertEqual(result['ego']['observation_frame'],13);self.assertEqual(result[2]['observation_frame'],13-age)
            np.testing.assert_array_equal(result['ego']['lidar_poses'][0],result['ego']['lidar_poses_clean'][0])
            np.testing.assert_array_equal(result['ego']['object_bbx_center'],[13])
    def test_rotation_inverse_and_cycle_consistency(self):
        _,result=item(1,True,x=.2,y=.2,z=.2,roll=.5,yaw=.5,pitch=.5);pair=result['ego']['pairwise_t_matrix']
        for i in range(3):
            for j in range(3):
                r=pair[i,j,:3,:3];np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12);self.assertAlmostEqual(np.linalg.det(r),1.)
                np.testing.assert_allclose(pair[j,i]@pair[i,j],np.eye(4),atol=1e-12)
        np.testing.assert_allclose(pair[1,2]@pair[0,1],pair[0,2],atol=1e-12)
    def test_legacy_stream_not_changed_by_extra_axes(self):
        planar,_=item(x=.2,y=.2,yaw=.5);full,_=item(x=.2,y=.2,yaw=.5,z=.2,roll=.5,pitch=.5)
        for agent,error in planar.audit[0]['pose']['remote_errors'].items():
            for key in ('dx_m','dy_m','dyaw_deg'):self.assertEqual(error[key],full.audit[0]['pose']['remote_errors'][agent][key])
    def test_flat_z_omitted_by_native_BEV_but_full_geometry_changes(self):
        dataset,_=item(z=.5);changes=dataset.audit[0]['pose']['path_changes']
        self.assertEqual(changes['native_bev_affine_max_abs'],0.);self.assertGreater(changes['full_pairwise_max_abs'],0.);self.assertGreater(changes['late_transform_max_abs'],0.)
    def test_tilted_z_can_project_to_BEV_and_rotation_reaches_BEV(self):
        for kwargs in (dict(z=.5),dict(roll=.5),dict(pitch=.5)):
            dataset,_=item(tilt=True,**kwargs);self.assertGreater(dataset.audit[0]['pose']['path_changes']['native_bev_affine_max_abs'],0.)
    def test_world_rotation_convention(self):
        # CARLA roll/pitch signs differ from a naive right-handed xyz Euler helper.
        np.testing.assert_allclose(world([0,0,0,90,0,0])@np.array([0,1,0,1]),[0,0,-1,1],atol=1e-12)
        np.testing.assert_allclose(world([0,0,0,0,0,90])@np.array([1,0,0,1]),[0,0,1,1],atol=1e-12)
    def test_reject_invalid_std(self):
        for values in ({},std(z=-1),std(roll=float('nan'))):
            with self.assertRaises(ValueError):checked_std(values)
    def test_prediction_archive_verification_rejects_changed_output(self):
        archives=reference('_six_test_archive','age_sensitivity_v1','prediction_archive.py')
        from zipfile import ZipFile
        from io import BytesIO
        with tempfile.TemporaryDirectory() as temp:
            paths=[Path(temp)/f'{i}.zip' for i in range(3)]
            for i,path in enumerate(paths):
                stream=BytesIO();np.savez_compressed(stream,pred_boxes=np.array([float(i==2)]),pred_scores=np.ones(1),gt_boxes=np.zeros(1))
                with ZipFile(path,'w') as z:z.writestr('000000.npz',stream.getvalue())
            archives.verify_archives(paths[0],paths[1],1)
            with self.assertRaises(AssertionError):archives.verify_archives(paths[0],paths[2],1)
    def test_suite_invariants_reject_wrong_links_or_GT(self):
        rows=stage_plan(SETTINGS,'smoke');results={c['name']:dict(status='ORIGINAL_COSDH_SIXDOF_CASE_OK',condition=c,completed_frames=10,invariant_audit_frames=10,seed=303,epoch=26,
            gt_sha256='gt',frame_indices_sha256='frames',fixed_inputs_sha256=str(c['age']),clean_links_sha256=str(c['age']),ap30=.9,ap50=.8,ap70=.7) for c in rows}
        validate(results,rows,10)
        for key in ('gt_sha256','clean_links_sha256','seed'):
            bad=copy.deepcopy(results);bad['zero6'][key]='changed'
            with self.assertRaises(ValueError):validate(bad,rows,10)
    def test_prior_reference_mismatch_not_silenced(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'suite.json';self.assertEqual(prior_check({},path,read)['status'],'NOT_AVAILABLE')
            results={n:dict(gt_sha256='gt',frame_indices_sha256='frames',completed_frames=2090,ap30=.9,ap50=.8,ap70=.7) for n in ('clean','ego','zero6','legacy_planar','age1_clean_pose','age1_planar')}
            old=dict(status='JOINT_SPATIOTEMPORAL_FULL_OK',seed=303,epoch=26,completed_frames_per_case=2090,gt_sha256='gt',frame_indices_sha256='frames',
                cases={n:dict(ap30=.9,ap50=.8,ap70=.7) for n in ('clean','ego','zero','age0_xy0.2_yaw0.5','age1_xy0_yaw0','age1_xy0.2_yaw0.5')})
            save(path,old);self.assertEqual(prior_check(results,path,read)['status'],'MATCHED')
            old['cases']['zero']['ap70']=.71;save(path,old);self.assertEqual(prior_check(results,path,read)['status'],'FAILED')


if __name__=='__main__':unittest.main(verbosity=2)
