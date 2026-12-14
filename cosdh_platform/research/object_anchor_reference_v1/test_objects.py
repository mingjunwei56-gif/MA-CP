from io import BytesIO
import json
import random
from types import SimpleNamespace as NS
import unittest
from zipfile import ZipFile
import numpy as np
import torch

from object_codec import encode,decode,MAX_OBJECTS
from local_detection import singleton,fingerprint,predict,preserve_random_state
from collect_objects import ObjectObserver,instrument_api

FRAME='b'*64;WEIGHT='a'*64


def batch_fixture():
    features=torch.arange(3*4*4,dtype=torch.float32).reshape(3,4,4)
    coords=torch.tensor([[0,0,0,0],[1,0,0,1],[1,0,1,0]],dtype=torch.int32)
    return dict(ego=dict(processed_lidar=dict(voxel_features=features,voxel_num_points=torch.tensor([2,3,1],dtype=torch.int32),voxel_coords=coords),
        record_len=torch.tensor([2]),cav_id_list=['A','B'],anchor_box=torch.zeros(1,1,2,7),pairwise_t_matrix='must not be read',object_bbx_center='must not be read'))


class Model:
    training=False
    def __init__(self):self.calls=0
    def __call__(self,data):
        if set(data)!= {'processed_lidar','record_len','_ego_flag'} or data['_ego_flag'] is not False or data['record_len'].tolist()!=[1]:raise AssertionError('Non-local detector input')
        if not torch.all(data['processed_lidar']['voxel_coords'][:,0]==0):raise AssertionError('Non-local coordinate prefix')
        self.calls+=1
        return {'value':float(data['processed_lidar']['voxel_features'].sum()),'reg_preds':torch.zeros((1,14,1,1))}


class Postprocessor:
    params=dict(target_args=dict(score_threshold=.2),nms_thresh=.15,order='hwl',gt_range=[-10,-10,-3,10,10,1])
    def post_process(self,data,output):
        local=data['ego']
        if set(local)!= {'anchor_box','transformation_matrix'}:raise AssertionError('Unexpected GT/pose in decoder')
        if not torch.equal(local['transformation_matrix'],torch.eye(4)):raise AssertionError('Not local identity decode')
        boxes=torch.zeros((1,8,3));boxes[:,:,0]=output['ego']['value']
        return boxes,torch.tensor([.75])


class ObjectTests(unittest.TestCase):
    def test_codec_exact_fp32_and_empty_messages(self):
        rng=np.random.default_rng(303);boxes=rng.normal(size=(7,8,3)).astype(np.float32);scores=rng.uniform(size=7).astype(np.float32)
        p=encode(boxes,scores,agent_id='A',frame_token=FRAME,checkpoint=WEIGHT);b,s=decode(p,agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)
        self.assertEqual(boxes.tobytes(),b.tobytes());self.assertEqual(scores.tobytes(),s.tobytes())
        p0=encode(np.zeros((0,8,3)),np.zeros(0),agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)
        self.assertEqual(len(p)-len(p0),700);self.assertEqual(decode(p0,agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)[0].shape,(0,8,3))

    def test_codec_rejects_crc_route_invalid_values_and_truncation(self):
        boxes=np.zeros((1,8,3));scores=np.array([.5]);p=encode(boxes,scores,agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)
        with self.assertRaises(ValueError):decode(p,agent_id='B',frame_token=FRAME,checkpoint=WEIGHT)
        bad=bytearray(p);bad[-1]^=1
        with self.assertRaises(ValueError):decode(bytes(bad),agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)
        with self.assertRaises(ValueError):decode(p[:-1],agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)
        with self.assertRaises(ValueError):encode(boxes,np.array([1.1]),agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)
        with self.assertRaises(ValueError):encode(np.zeros((MAX_OBJECTS+1,8,3)),np.zeros(MAX_OBJECTS+1),agent_id='A',frame_token=FRAME,checkpoint=WEIGHT)

    def test_singleton_own_only_and_cloned(self):
        batch=batch_fixture();content=batch['ego'];own=singleton(content,0);old=fingerprint(own)
        content['processed_lidar']['voxel_features'][1:]+=1000;content['pairwise_t_matrix']='changed';content['object_bbx_center']='changed'
        self.assertEqual(fingerprint(singleton(content,0)),old)
        content['processed_lidar']['voxel_features'][0]+=100
        self.assertEqual(fingerprint(own),old);self.assertNotEqual(fingerprint(singleton(content,0)),old)
        remote=singleton(content,1);self.assertEqual(len(remote['processed_lidar']['voxel_features']),2)
        self.assertTrue(torch.all(remote['processed_lidar']['voxel_coords'][:,0]==0))

    def test_local_decode_has_no_gt_and_empty_voxels_skip_forward(self):
        batch=batch_fixture();model=Model();pp=Postprocessor();data=singleton(batch['ego'],0)
        boxes,scores,ran=predict(model,data,batch['ego']['anchor_box'],pp);self.assertTrue(ran);self.assertEqual(boxes.shape,(1,8,3));self.assertEqual(model.calls,1)
        empty=singleton(batch['ego'],9);b,s,ran=predict(model,empty,batch['ego']['anchor_box'],pp)
        self.assertFalse(ran);self.assertEqual(model.calls,1);self.assertEqual(b.shape,(0,8,3))
        model.training=True
        with self.assertRaises(ValueError):predict(model,data,batch['ego']['anchor_box'],pp)

    def test_extra_detection_does_not_change_random_streams(self):
        random.seed(303);np.random.seed(303);torch.manual_seed(303)
        expected=(random.random(),np.random.random(),torch.rand(1).item())
        random.seed(303);np.random.seed(303);torch.manual_seed(303)
        with preserve_random_state():random.random();np.random.random();torch.rand(100)
        self.assertEqual(expected,(random.random(),np.random.random(),torch.rand(1).item()))

    def test_observer_caches_only_identical_inputs_and_charges_passes(self):
        plan=dict(samples=[dict(official_source='train',dataset_index=7,scene_id='s',timestamp_key='000005',role='fit')],conditions=['clean','pose_mixture'])
        with ZipFile(BytesIO(),'w') as z:
            observer=ObjectObserver(plan,z);model=Model();batch=batch_fixture();pp=Postprocessor()
            for condition in plan['conditions']:
                observer.begin('train',7,condition,pp);observer.before_forward(model,batch)
            observer.finish(plan);self.assertEqual(model.calls,2);self.assertEqual(observer.counts['cached_input_verifications'],2)
            self.assertEqual(len(z.namelist()),4);self.assertEqual(observer.counts['fp32_verified_packets'],2)

    def test_cache_rejects_changed_local_input(self):
        plan=dict(samples=[dict(official_source='train',dataset_index=7,scene_id='s',timestamp_key='000005',role='fit')],conditions=['clean','pose_mixture'])
        with ZipFile(BytesIO(),'w') as z:
            observer=ObjectObserver(plan,z);model=Model();batch=batch_fixture();pp=Postprocessor()
            observer.begin('train',7,'clean',pp);observer.before_forward(model,batch)
            batch['ego']['processed_lidar']['voxel_features'][0]+=1
            observer.begin('train',7,'pose_mixture',pp)
            with self.assertRaisesRegex(AssertionError,'own-voxel detector input differs'):observer.before_forward(model,batch)

    def test_wrapper_preserves_original_dataset_and_feature_return(self):
        plan=dict(samples=[dict(official_source='train',dataset_index=7,scene_id='s',timestamp_key='000005',role='fit')],conditions=['clean','pose_mixture'])
        batch=batch_fixture();feature=np.zeros((2,64,2,2));calls=[]
        class Dataset:
            def __init__(self,base,settings):self.pose=NS(position_std=0.,yaw_std=0.)
            def __getitem__(self,index):return batch
        def extract(model,data):calls.append(data);return feature
        pilot=NS(extract=extract);factory=lambda:NS(DiagnosticDataset=Dataset,pilot=pilot)
        with ZipFile(BytesIO(),'w') as z:
            observer=ObjectObserver(plan,z);restore=[];api=instrument_api(factory,observer,restore);model=Model()
            dataset=api.DiagnosticDataset(NS(proj_first=False,root_dir='train',post_processor=Postprocessor()),{})
            for condition in plan['conditions']:
                dataset.pose.position_std=0. if condition=='clean' else .2
                self.assertIs(dataset[7],batch);self.assertIs(api.pilot.extract(model,batch),feature)
            observer.finish(plan);self.assertEqual(model.calls,2);self.assertEqual(len(calls),2)
            for module,name,value in restore:setattr(module,name,value)
            self.assertIs(pilot.extract,extract)


if __name__=='__main__':unittest.main(verbosity=2)
