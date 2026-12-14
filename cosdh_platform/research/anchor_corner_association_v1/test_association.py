import inspect
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from association import associate,maximum_compatible_pairs,offline_count_bound
from run_association import analyze,REFERENCE,sha
from run_corners import analyze as previous_analyze
from test_shape import capture_fixture


def exhaustive_count(graph):
    best=0;n,m=graph.shape
    for choices in itertools.product(range(-1,m),repeat=n):
        targets=[j for j in choices if j>=0]
        if len(targets)!=len(set(targets)):continue
        if all(j<0 or graph[i,j] for i,j in enumerate(choices)):best=max(best,len(targets))
    return best


class AssociationTests(unittest.TestCase):
    def test_augmenting_path_recovers_match_that_greedy_misses(self):
        graph=np.array([[True,True],[True,False]])
        pairs=maximum_compatible_pairs(graph);self.assertEqual(len(pairs),2)
        self.assertEqual(len(set(pairs[:,0])),2);self.assertEqual(len(set(pairs[:,1])),2)
        self.assertTrue(all(graph[i,j] for i,j in pairs))

    def test_maximum_count_matches_exhaustive_small_graphs(self):
        rng=np.random.default_rng(303)
        for shape in ((2,3),(3,2),(3,3),(4,3)):
            for _ in range(8):
                graph=rng.random(shape)<.5;self.assertEqual(len(maximum_compatible_pairs(graph)),exhaustive_count(graph))

    def test_estimated_pose_association_needs_no_semantics_or_truth(self):
        self.assertEqual(list(inspect.signature(associate).parameters),['source_xy','target_xy','estimated_transform'])
        xy=np.array([[0.,0.],[2.,0.],[0.,2.],[2.,2.]]);t=np.eye(4);t[:2,3]=[.2,.1]
        np.testing.assert_array_equal(associate(xy,xy,t),[[0,0],[1,1],[2,2],[3,3]])

    def test_range_ambiguity_and_empty_cases(self):
        xy=np.array([[0.,0.],[1.,0.]])
        self.assertEqual(len(associate(xy,xy+100,np.eye(4))),0)
        self.assertEqual(len(associate(np.empty((0,2)),xy,np.eye(4))),0)
        repeated=np.zeros((2,2));self.assertEqual(len(associate(repeated,repeated,np.eye(4))),0)
        np.testing.assert_array_equal(associate(np.array([[0.,0.]]),np.array([[.1,0.]]),np.eye(4)),[[0,0]])

    def test_truth_bound_does_not_change_estimated_association(self):
        source=np.array([[0.,0.],[2.,0.]]);target=source+[1.,0.];estimated=np.eye(4)
        a=associate(source,target,estimated);truth=np.eye(4);truth[0,3]=1.
        self.assertEqual(offline_count_bound(source,target,truth)['0.2'],2)
        self.assertEqual(offline_count_bound(source,target,np.eye(4))['0.2'],0)
        np.testing.assert_array_equal(a,associate(source,target,estimated))

    def test_offline_capacity_is_monotonic_and_limited_by_pool(self):
        s=np.array([[0.,0.],[.4,0.],[1.5,0.]]);t=np.array([[.1,0.],[.9,0.]])
        bound=offline_count_bound(s,t,np.eye(4));values=list(bound.values())
        self.assertEqual(values,sorted(values));self.assertTrue(all(n<=2 for n in values))

    def test_full_recomputed_pool_and_reference_reproduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp);capture=work/'capture';capture.mkdir();capture_fixture(capture)
            result,local,decisions=previous_analyze(capture);reference=work/'previous';reference.mkdir()
            result.update(source_sha256=json.loads((REFERENCE/'manifest.json').read_text(encoding='utf-8')),input_capture=str(capture))
            (reference/'result.json').write_text(json.dumps(result),encoding='utf-8')
            for name,rows in (('local_candidates.jsonl',local),('decisions.jsonl',decisions)):
                (reference/name).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            before={str(p.relative_to(work)):sha(p) for p in work.rglob('*') if p.is_file()}
            report,rows=analyze(reference)
            self.assertEqual(report['samples'],6);self.assertEqual(report['original_bitwise_verified_samples'],6)
            self.assertEqual(report['previous_fixed_corner_verified_samples'],6);self.assertEqual(report['capacity']['clean_agent_frames'],3)
            self.assertFalse(report['training']);self.assertFalse(report['AP_evaluated'])
            for r in rows:self.assertEqual(r['modes']['fixed_corner']['application_bytes'],r['modes']['independent_corner']['application_bytes'])
            self.assertEqual(before,{str(p.relative_to(work)):sha(p) for p in work.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main(verbosity=2)
