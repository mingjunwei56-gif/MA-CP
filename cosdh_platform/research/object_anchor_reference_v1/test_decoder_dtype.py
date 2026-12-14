"""Execute unchanged upstream decoder/corner/projection functions, no NMS imports."""
import ast
import copy
from types import SimpleNamespace as NS
import unittest
import numpy as np
import torch

from object_release import ROOT
from local_detection import predict,singleton
from test_objects import batch_fixture


def load_functions(path,names,namespace,class_name=None):
    tree=ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    body=next(n.body for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name) if class_name else tree.body
    functions=[copy.deepcopy(n) for n in body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in functions}!=set(names):raise AssertionError('Upstream regression functions not found')
    for function in functions:function.decorator_list=[]
    # Function bodies are taken directly from pinned files; only staticmethod
    # decoration is removed so optional C++/visualization imports are unnecessary.
    module=ast.Module(body=functions,type_ignores=[]);exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)
    return NS(**{name:namespace[name] for name in names})


def upstream():
    root=ROOT/'CoSDH-main/opencood'
    common=load_functions(root/'utils/common_utils.py',('check_numpy_to_torch','rotate_points_along_z'),dict(torch=torch,np=np))
    boxes=load_functions(root/'utils/box_utils.py',('boxes_to_corners_3d','project_box3d'),dict(torch=torch,np=np,common_utils=common))
    decoder=load_functions(root/'data_utils/post_processor/voxel_postprocessor.py',('delta_to_boxes3d',),dict(torch=torch,np=np),class_name='VoxelPostprocessor')
    return decoder,boxes


def anchors(dtype):
    return torch.tensor([[[[0.,0.,0.,1.5,1.6,4.,0.],[2.,0.,0.,1.5,1.6,4.,0.]]]],dtype=dtype)


class DecoderDtypeTests(unittest.TestCase):
    def test_old_anchor_dtype_identity_reproduces_actual_projection_failure(self):
        decoder,boxes=upstream();a=anchors(torch.float64);reg=torch.zeros((1,14,1,1),dtype=torch.float32)
        decoded=decoder.delta_to_boxes3d(reg,a);corners=boxes.boxes_to_corners_3d(decoded[0],order='hwl')
        self.assertEqual(a.dtype,torch.float64);self.assertEqual(corners.dtype,torch.float32)
        with self.assertRaises(RuntimeError):boxes.project_box3d(corners,torch.eye(4,dtype=a.dtype))

    def test_corrected_adapter_runs_original_decode_and_projection(self):
        decoder,boxes=upstream();a=anchors(torch.float64);a_before=a.clone();reg=torch.zeros((1,14,1,1),dtype=torch.float32)
        class Model:
            training=False
            def __call__(self,data):return dict(reg_preds=reg)
        class Postprocessor:
            def post_process(self,data,output):
                local=data['ego'];decoded=decoder.delta_to_boxes3d(output['ego']['reg_preds'],local['anchor_box'])
                corners=boxes.boxes_to_corners_3d(decoded[0],order='hwl')
                self_dtype=local['transformation_matrix'].dtype
                if self_dtype!=corners.dtype:raise AssertionError('Identity/decoded corner dtype mismatch')
                return boxes.project_box3d(corners,local['transformation_matrix']),torch.full((len(corners),),.75)
        result,scores,ran=predict(Model(),singleton(batch_fixture()['ego'],0),a,Postprocessor())
        expected=boxes.boxes_to_corners_3d(decoder.delta_to_boxes3d(reg,a)[0],order='hwl')
        self.assertTrue(ran);np.testing.assert_array_equal(result,expected.numpy());self.assertEqual(scores.shape,(2,))
        self.assertEqual(a.dtype,torch.float64);self.assertTrue(torch.equal(a,a_before));self.assertEqual(reg.dtype,torch.float32)

    def test_original_geometry_promotion_for_anchor_and_regression_dtypes(self):
        decoder,boxes=upstream()
        for anchor_dtype in (torch.float32,torch.float64):
            for regression_dtype in (torch.float32,torch.float64):
                with self.subTest(anchor=anchor_dtype,regression=regression_dtype):
                    a=anchors(anchor_dtype);reg=torch.zeros((1,14,1,1),dtype=regression_dtype)
                    class Model:
                        training=False
                        def __call__(self,data):return dict(reg_preds=reg)
                    class Postprocessor:
                        def post_process(self,data,output):
                            c=boxes.boxes_to_corners_3d(decoder.delta_to_boxes3d(output['ego']['reg_preds'],data['ego']['anchor_box'])[0],order='hwl')
                            return boxes.project_box3d(c,data['ego']['transformation_matrix']),torch.full((len(c),),.75)
                    result,_,_=predict(Model(),singleton(batch_fixture()['ego'],0),a,Postprocessor())
                    self.assertEqual(result.shape,(2,8,3));self.assertTrue(np.isfinite(result).all())


if __name__=='__main__':unittest.main(verbosity=2)
