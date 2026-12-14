"""CPU integration with ORIGINAL Communication/Where2comm/MaxFusion/scatter/warps."""
import ast
from collections import OrderedDict
import copy
import importlib.util
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from feedback_release import HERE,ROOT,read
from feedback_data import FeedbackDataset,preserve_rng,tree_hash,demand_map
from feedback_geometry import geometry,pose_error,sample_demand,compare_masks
from feedback_intervention import FeedbackIntervention
from feedback_analysis import zero_counts,mask_summary,describe,check_reference
from evaluate_feedback import equal_tree,compare_arrays,write_prediction,load_prediction

SETTINGS=read(HERE/'settings.json');UP=ROOT/'CoSDH-main/opencood'
space=dict(np=np,torch=torch,nn=nn,F=F,random=random)
def original(path,names):
    tree=ast.parse((UP/path).read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise AssertionError('Missing pinned original definitions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(UP/path),'exec'),space)
original('utils/transformation_utils.py',('x_to_world','normalize_pairwise_tfm'))
original('models/sub_modules/torch_transformation_utils.py',('warp_affine_simple',))
original('models/sub_modules/point_pillar_scatter.py',('SimplePointPillarScatter',))
original('models/comm_modules/where2comm.py',('Communication',))
original('models/fuse_modules/fusion_in_one.py',('regroup','MaxFusion','Where2comm'))
world=space['x_to_world'];normalize=space['normalize_pairwise_tfm'];Scatter=space['SimplePointPillarScatter'];Where=space['Where2comm']

def seed():random.seed(303);np.random.seed(303);torch.manual_seed(303)
def std(**values):return {k:float(values.get(k,0.)) for k in SETTINGS['pose_order']}

class TinyDataset:
    train=False;proj_first=False;len_record=[8,16]
    def __init__(self):self.omit_history_id=False
    def __len__(self):return 16
    def retrieve_base_data(self,index):
        values=OrderedDict()
        for agent in (1,2):values[agent]=dict(ego=agent==1,frame=index,pose=np.array([float(index),float(agent),0,0,0,0]))
        if self.omit_history_id:values.pop(1)
        return values
    def get_item_test(self,raw,index):
        output=OrderedDict()
        for number,(agent,content) in enumerate(raw.items()):
            features=torch.rand(2,4)+np.random.rand()+random.random();coords=torch.tensor([[0,0,2,index%7],[0,0,3,2]])
            output['ego' if number==0 else agent]=dict(cav_id_list=[agent]+[a for a in raw if a!=agent],lidar_poses=np.stack([content['pose']]+[raw[a]['pose'] for a in raw if a!=agent]),
                lidar_poses_clean=np.stack([content['pose']]+[raw[a]['pose'] for a in raw if a!=agent]),
                processed_lidar=dict(voxel_features=features,voxel_coords=coords,voxel_num_points=torch.tensor([index%6+1,8])),
                object_bbx_center=np.array([index]),object_bbx_mask=np.ones(1),object_ids=[index],label_dict={'gt':index},transformation_matrix_clean=np.eye(4))
        return output
    def __getitem__(self,index):return self.get_item_test(self.retrieve_base_data(index),index)
    def collate_batch_test(self,items):
        # Real visualization collation can consume RNG as well.
        random.random();np.random.rand();torch.rand(1)
        return copy.deepcopy(items[0])

class Model(nn.Module):
    """Synthetic detector shell; all selection/warping/fusion operators are original."""
    def __init__(self):
        super().__init__();self.req_points_threshold=4;self.voxel_size=[1.,1.,4.]
        self.simple_scatter=Scatter(1,[8,6,1])
        self.fusion_net=nn.ModuleList([Where(dict(fully=False,fusion='max',communication={'threshold':.01,'gaussian_smooth':{'k_size':5,'c_sigma':1.}}),2) for _ in range(3)])
    def forward(self,content):
        if not content.get('_ego_flag',True):return dict(cls_preds=torch.ones(1,2,6,8),reg_preds=torch.ones(1,7,6,8)*2)
        lidar=content['processed_lidar'];req=(self.simple_scatter(lidar['voxel_num_points'].unsqueeze(1),lidar['voxel_coords']).float()<4).float()
        lengths=content['record_len'];affine=normalize(content['pairwise_t_matrix'].clone(),6,8,1.)
        x=torch.arange(2*2*6*8,dtype=torch.float32).reshape(2,2,6,8)/100
        confidence=torch.ones(2,2,6,8)*2
        output=[module(x*(i+1),confidence,lengths,affine,req)[0] for i,module in enumerate(self.fusion_net)]
        return dict(cls_preds=sum(output),reg_preds=output[0])

def fixture():
    seed();model=Model().eval();pair=torch.eye(4)[None,None,None].repeat(1,2,2,1,1)
    batch=dict(ego=dict(cav_id_list=[1,2],record_len=torch.tensor([2]),pairwise_t_matrix=pair,
        processed_lidar=dict(voxel_coords=torch.tensor([[0,0,2,3],[1,0,1,1]]),voxel_num_points=torch.tensor([8,8]))),
        remote=dict(cav_id_list=[2,1],record_len=torch.tensor([2]),pairwise_t_matrix=pair.clone()))
    feedback=dict(frame=6,source_frame=5,receiver_id='1',current_pose=np.zeros(6),source_pose=np.array([-1.,0,0,0,0,0]),
        voxel_coords=torch.tensor([[0,0,2,2]]),voxel_num_points=torch.tensor([8]))
    return model,batch,feedback
def infer(model,batch):
    output={}
    for key,content in batch.items():content['_ego_flag']=key=='ego';output[key]=model(content)
    return output

class Tests(unittest.TestCase):
    def test_six_modes_one_seed_and_no_feature_age(self):
        self.assertEqual(len(SETTINGS['modes']),6);self.assertEqual(SETTINGS['seed'],303);self.assertEqual(SETTINGS['feedback_age_frames'],1)
        self.assertEqual(SETTINGS['expected_full_frames'],2090)
    def test_history_extraction_leaves_current_item_and_all_CPU_RNG_identical(self):
        seed();base=TinyDataset();expected=base.collate_batch_test([base[13]]);future=(random.random(),np.random.rand(),torch.rand(3))
        seed();dataset=FeedbackDataset(TinyDataset(),1);actual=dataset.collate_batch_test([dataset[13]]);next_future=(random.random(),np.random.rand(),torch.rand(3))
        self.assertEqual(tree_hash(expected),tree_hash(actual));self.assertEqual(future[:2],next_future[:2]);self.assertTrue(torch.equal(future[2],next_future[2]))
        self.assertEqual(dataset.feedback['source_frame'],12);self.assertEqual(dataset.feedback['receiver_id'],'1')
        self.assertEqual(set(dataset.feedback),{'frame','source_frame','receiver_id','scene','current_pose','source_pose','voxel_coords','voxel_num_points'})
    def test_history_never_crosses_scene_and_invalid_identity_rejected(self):
        with self.assertRaises(ValueError):FeedbackDataset(TinyDataset(),1)[8]
        base=TinyDataset();dataset=FeedbackDataset(base,1);seed()
        # Missing historical ID is checked, not silently substituted with another vehicle.
        original_retrieve=base.retrieve_base_data
        def retrieve(i):
            values=original_retrieve(i)
            if i==12:values.pop(1)
            return values
        base.retrieve_base_data=retrieve
        with self.assertRaises(ValueError):dataset[13]
    def test_rng_restored_on_extraction_error(self):
        seed();expected=(random.random(),np.random.rand(),torch.rand(2));seed()
        with self.assertRaises(RuntimeError):
            with preserve_rng():random.random();np.random.rand();torch.rand(10);raise RuntimeError('synthetic history failure')
        actual=(random.random(),np.random.rand(),torch.rand(2));self.assertEqual(expected[:2],actual[:2]);self.assertTrue(torch.equal(expected[2],actual[2]))
    def test_original_density_rule_counts_and_empty_grid_cells(self):
        model,batch,_=fixture();value=demand_map(model.simple_scatter,torch.tensor([3,4,8]),torch.tensor([[0,0,0,0],[0,0,0,1],[0,0,0,2]]),4,'cpu')
        self.assertEqual(value[0,0,0,:4].tolist(),[1,0,0,1])
        with self.assertRaises(ValueError):demand_map(model.simple_scatter,torch.tensor([8]),torch.tensor([[1,0,0,0]]),4,'cpu')
    def test_backward_mapping_known_translation_and_shared_sender_cancellation(self):
        current=np.array([1.,2.,.3,1.,3.,2.]);past=np.array([0.,2.,.2,.5,2.,1.]);error=pose_error(303,13,SETTINGS['feedback_pose_std'])
        matrix,reported=geometry(current,past,error,world)
        for sender in (np.zeros(6),np.array([20.,-4.,1.,2.,4.,3.])):
            equivalent=np.linalg.solve(world(reported),world(sender))@np.linalg.solve(world(sender),world(current))
            np.testing.assert_allclose(matrix,equivalent,atol=1e-12)
    def test_sampling_direction_binary_nearest_and_coverage(self):
        source=torch.zeros(1,1,6,8);source[0,0,2,4]=1
        matrix,_=geometry(np.array([1.,0,0,0,0,0]),np.zeros(6),np.zeros(6),world)
        output,audit=sample_demand(source,matrix,1.,normalize)
        self.assertEqual(output[0,0,2,3],1);self.assertEqual(output.sum(),1);self.assertEqual(audit['outside_cells'],6)
        self.assertTrue(torch.all((output==0)|(output==1)))
    def test_each_axis_and_seed_deterministic_no_global_RNG_consumption(self):
        seed();expected=(np.random.rand(),random.random());seed()
        for axis in SETTINGS['pose_order']:
            error=pose_error(303,13,std(**{axis:.2}));self.assertEqual(np.count_nonzero(error),1)
            np.testing.assert_array_equal(error,pose_error(303,13,std(**{axis:.2})))
        self.assertEqual(expected,(np.random.rand(),random.random()))
    def test_clean_and_identity_original_outputs_and_masks_bitwise(self):
        model,batch,feedback=fixture();adapter=FeedbackIntervention(model,SETTINGS,normalize,world);fingerprint=tree_hash(batch)
        with torch.no_grad():
            untouched=infer(model,{k:dict(v) for k,v in batch.items()})
            with adapter.mode('native_reference',batch,feedback) as variant:
                self.assertNotIn('forward',model.fusion_net[0].naive_communication.__dict__)
                native=infer(model,variant)
            masks=adapter.masks
            with adapter.mode('zero_identity',batch,feedback) as variant:identity=infer(model,variant)
        self.assertTrue(equal_tree(untouched,native));self.assertTrue(equal_tree(native,identity));self.assertTrue(equal_tree(masks,adapter.masks));self.assertEqual(tree_hash(batch),fingerprint)
    def test_perturbed_feedback_changes_selection_only(self):
        model,batch,feedback=fixture();adapter=FeedbackIntervention(model,SETTINGS,normalize,world);fingerprint=tree_hash(batch)
        with torch.no_grad():
            with adapter.mode('native_reference',batch,feedback) as variant:native=infer(model,variant)
            inputs,masks,late,confidence=adapter.inputs,adapter.masks,adapter.late_outputs,adapter.feedback_audit
            for mode in ('feedback_pose','feedback_age1','feedback_joint'):
                with adapter.mode(mode,batch,feedback) as variant:changed=infer(model,variant)
                self.assertTrue(equal_tree(inputs,adapter.inputs));self.assertTrue(equal_tree(late,adapter.late_outputs));self.assertTrue(equal_tree(confidence,adapter.feedback_audit))
                self.assertEqual(tree_hash(batch),fingerprint);self.assertTrue(torch.all(adapter.masks[0][0]==1))
                if mode=='feedback_age1':
                    self.assertFalse(equal_tree(masks,adapter.masks));self.assertFalse(equal_tree(native['ego'],changed['ego']))
                self.assertEqual(adapter.metadata['source_frame'],5 if mode!='feedback_pose' else 6)
    def test_same_feedback_error_across_age_modes_and_scales(self):
        model,batch,feedback=fixture();adapter=FeedbackIntervention(model,SETTINGS,normalize,world)
        with torch.no_grad():
            with adapter.mode('feedback_pose',batch,feedback) as variant:infer(model,variant)
            error=adapter.metadata['pose_error']
            with adapter.mode('feedback_joint',batch,feedback) as variant:infer(model,variant)
        self.assertEqual(error,adapter.metadata['pose_error']);self.assertEqual(set(adapter.masks),{0,1,2})
    def test_restoration_after_exception_and_nonreentrance(self):
        model,batch,feedback=fixture();adapter=FeedbackIntervention(model,SETTINGS,normalize,world)
        with self.assertRaises(RuntimeError):
            with adapter.mode('feedback_pose',batch,feedback):raise RuntimeError('synthetic model error')
        self.assertFalse(adapter.active)
        for module in model.fusion_net:
            self.assertNotIn('forward',module.naive_communication.__dict__);self.assertFalse(module._forward_pre_hooks);self.assertFalse(module.naive_communication._forward_hooks)
        with torch.no_grad(),adapter.mode('zero_identity',batch,feedback) as variant:
            with self.assertRaises(RuntimeError):
                with adapter.mode('feedback_pose',batch,feedback):pass
            infer(model,variant)
    def test_preparation_error_does_not_leave_adapter_active(self):
        model,batch,feedback=fixture();adapter=FeedbackIntervention(model,SETTINGS,normalize,world);feedback['current_pose']=np.array([float('nan')]*6)
        with self.assertRaises(ValueError):
            with adapter.mode('feedback_pose',batch,feedback):pass
        self.assertFalse(adapter.active)
    def test_mask_miss_extra_denominators_and_no_remote_case(self):
        first=torch.tensor([[[[1,1,1]]],[[[1,0,1]]]],dtype=torch.float32);second=torch.tensor([[[[1,1,1]]],[[[0,1,1]]]],dtype=torch.float32)
        value=mask_summary(compare_masks(first,second));self.assertEqual(value['missed'],1);self.assertEqual(value['extra'],1);self.assertEqual(value['missed_fraction_of_original_selected'],.5)
        self.assertIsNone(mask_summary(compare_masks(first[:1],second[:1]))['selected_fraction'])
    def test_frame_archives_and_changed_array_rejected(self):
        from zipfile import ZipFile
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'predictions.zip';arrays=dict(pred_boxes=np.ones((1,8,3),np.float32),pred_scores=np.ones(1,np.float32),gt_boxes=np.zeros((1,8,3),np.float32))
            with ZipFile(path,'w') as archive:write_prediction(archive,0,arrays)
            with ZipFile(path) as archive:actual=load_prediction(archive,0)
            compare_arrays(arrays,actual,'test');actual['pred_scores'][0]=0
            with self.assertRaises(AssertionError):compare_arrays(arrays,actual,'synthetic mismatch')
    def test_reference_failure_and_descriptive_contrast(self):
        rows={m:dict(frames=2090,ap30=.9,ap50=.8,ap70=.7) for m in SETTINGS['modes']}
        prior={name:dict(completed_frames=2090,gt_sha256='gt',frame_indices_sha256='i',fixed_inputs_sha256='f',clean_links_sha256='l',ap30=.9,ap50=.8,ap70=.7) for name in ('clean','ego')}
        self.assertFalse(check_reference(rows,prior,'i','f','l','gt',True));prior['ego']['ap70']=.71;self.assertTrue(check_reference(rows,prior,'i','f','l','gt',True))
        self.assertAlmostEqual(describe(rows)['feedback_age_pose_descriptive_contrast_pp'],0.)

if __name__=='__main__':unittest.main(verbosity=2)
