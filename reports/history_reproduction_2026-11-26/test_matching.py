import ast,types,unittest
import numpy as np
from shapely.geometry import Polygon
from analyze_saved import ROOT,frame_stats


class MatchingTests(unittest.TestCase):
    def test_cached_matching_matches_original_greedy(self):
        common=types.SimpleNamespace(torch_tensor_to_numpy=lambda x:x,
            convert_format=lambda boxes:np.array([Polygon(x[:4,:2]) for x in boxes]),
            compute_iou=lambda x,ys:np.array([x.intersection(y).area/x.union(y).area for y in ys],dtype=np.float32))
        path=ROOT/'CoSDH-main/opencood/utils/eval_utils.py'
        tree=ast.parse(path.read_text(encoding='utf8'))
        node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='caluclate_tp_fp')
        ns=dict(np=np,common_utils=common)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
        def boxes(centers):
            return np.array([[[x-1,-1,0],[x+1,-1,0],[x+1,1,0],[x-1,1,0]] for x in centers],dtype=np.float32).reshape(-1,4,3)
        for centers,gt_centers,scores in [([0,.2,4,8],[0,4],[.8,.9,.7,.2]),([],[],[]),([2],[],[.2]),([0,.01],[0],[.5,.5])]:
            pred=boxes(centers);gt=boxes(gt_centers);scores=np.array(scores,dtype=np.float32)
            got=frame_stats(pred,scores,gt)
            expected={t:dict(tp=[],fp=[],score=[],gt=0) for t in (.3,.5,.7)}
            for t in expected:ns['caluclate_tp_fp'](pred,scores,gt,expected,t)
            self.assertEqual(got,expected)


if __name__=='__main__':unittest.main(verbosity=2)
