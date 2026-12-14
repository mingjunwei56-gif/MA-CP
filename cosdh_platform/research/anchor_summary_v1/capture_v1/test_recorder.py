"""Instrumentation invariance, actual mask capture and strict replay checks."""
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

PARENT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PARENT))
import registration as reg
import anchors
import run_geometry as original_pilot
from recorder import observed_call,CaptureAdapter
from run_capture import check_reproduction
from capture_release import sha


def scene():
    rng=np.random.default_rng(17)
    target=rng.uniform(-12,12,(50,2))
    desc=rng.normal(size=(50,16));desc/=np.linalg.norm(desc,axis=1,keepdims=True)
    truth=reg.matrix([6,-4,np.deg2rad(10)])
    source=reg.project(target,np.linalg.inv(truth))
    initial=reg.matrix([.3,-.2,np.deg2rad(.5)])@truth
    return source,desc,target,truth,initial


class RecorderTests(unittest.TestCase):
    def test_actual_return_arrays_and_refit_mask_match_original_algorithm(self):
        sx,d,tx,truth,initial=scene()
        expected=reg.register(sx,d,tx,d,initial)
        result,observed=observed_call(reg.register,sx,d,tx,d,initial)
        np.testing.assert_array_equal(result[0],expected[0]);self.assertEqual(result[1],expected[1])
        self.assertTrue(result[1]['accepted'])
        self.assertEqual(int(observed['best'].sum()),result[1]['inliers'])
        np.testing.assert_array_equal(observed['a'],reg.project(sx[observed['matches'][:,0]],initial))
        np.testing.assert_array_equal(observed['b'],tx[observed['matches'][:,1]])
        mask=observed['best']
        residual=reg.project(observed['a'][mask],reg.matrix(result[1]['proposed_delta']))-observed['b'][mask]
        self.assertEqual(float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))),result[1]['rmse_after_m'])
        self.assertIsNone(sys.getprofile())

    def test_early_return_is_not_mislabeled_as_final_fit(self):
        sx,d,tx,truth,initial=scene()
        result,observed=observed_call(reg.register,sx[:2],d[:2],tx[:2],d[:2],initial)
        self.assertFalse(result[1]['accepted'])
        self.assertNotIn('best',observed)
        self.assertNotIn('proposed_delta',result[1])

    def test_profiler_restores_after_original_exception(self):
        sx,d,tx,truth,initial=scene()
        with self.assertRaises(ValueError):observed_call(reg.register,sx,d,tx,d,np.eye(2))
        self.assertIsNone(sys.getprofile())

    def test_existing_profiler_is_not_overwritten(self):
        observer=lambda *args:None
        sys.setprofile(observer)
        try:
            with self.assertRaises(RuntimeError):observed_call(reg.register,*scene()[:3])
            self.assertIs(sys.getprofile(),observer)
        finally:
            sys.setprofile(None)

    def pipeline(self,directory,limit=False):
        sx,d,tx,truth,initial=scene()
        if limit:sx,d,tx=sx[:2],d[:2],tx[:2]
        blob=anchors.encode_summary(tx,d,receiver_id='B',frame=8,time_ms=800,feature_id='fixture')
        _,qxy,qd=anchors.decode_summary(blob,receiver_id='B',frame=8,feature_id='fixture')
        original=dict(extract=lambda model,batch:np.zeros((2,64,12,24),dtype=np.float32),
            register=reg.register,encode_correction=anchors.encode_correction,pose_error=original_pilot.pose_error)
        pilot=SimpleNamespace(**original)
        context=lambda frame:dict(condition='noisy_age0',frame=8,sender_id='A',receiver_id='B',
            lidar_range=[-12,-6,-3,12,6,2],receiver_raw_anchors=(tx,d))
        model=SimpleNamespace(voxel_size=[.4,.4,4],scatter=SimpleNamespace(nx=48,ny=24))
        adapter=CaptureAdapter(pilot,directory,context)
        expected=reg.register(sx,d,qxy,qd,initial)
        before={key:value.copy() for key,value in dict(sx=sx,d=d,tx=tx,initial=initial).items()}
        with adapter.installed():
            pilot.extract(model,{})
            output=pilot.register(sx,d,qxy,qd,initial)
            packet=pilot.encode_correction(output[1]['delta'],blob,sender_id='A',receiver_id='B',frame=8)
            delta=anchors.decode_correction(packet,blob,sender_id='A',receiver_id='B',frame=8)
            pilot.pose_error(initial,truth)
            pilot.pose_error(reg.matrix(delta)@initial,truth)
        for key,function in original.items():self.assertIs(getattr(pilot,key),function)
        for key,value in dict(sx=sx,d=d,tx=tx,initial=initial).items():np.testing.assert_array_equal(value,before[key])
        np.testing.assert_array_equal(output[0],expected[0]);self.assertEqual(output[1],expected[1])
        self.assertEqual(adapter.count,1)
        record=json.loads((directory/'capture_frames.jsonl').read_text())
        with ZipFile(directory/'correspondences.zip') as archive:
            self.assertEqual(archive.read(record['actual_correction_packet_member']),packet)
            with np.load(BytesIO(archive.read(record['arrays_member'])),allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays['evaluation_only_clean_transform'],truth)
                np.testing.assert_array_equal(arrays['receiver_raw_xy'],tx)
                np.testing.assert_array_equal(arrays['sx'],sx)
                if limit:
                    self.assertFalse(record['actual_original_final_fit_available'])
                    self.assertFalse(arrays['actual_refit_inlier_mask'].any())
                else:
                    self.assertTrue(record['actual_original_final_fit_available'])
                    self.assertEqual(int(arrays['actual_refit_inlier_mask'].sum()),expected[1]['inliers'])

    def test_full_capture_packet_metrics_and_arrays_do_not_change_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:self.pipeline(Path(tmp))

    def test_fallback_capture_preserves_zero_delta_and_marks_missing_fit(self):
        with tempfile.TemporaryDirectory() as tmp:self.pipeline(Path(tmp),limit=True)

    def test_observer_bindings_restore_after_downstream_failure(self):
        funcs={name:(lambda *args:None) for name in ('extract','register','encode_correction','pose_error')}
        pilot=SimpleNamespace(**funcs)
        with tempfile.TemporaryDirectory() as tmp:
            adapter=CaptureAdapter(pilot,Path(tmp),lambda frame:{})
            with self.assertRaisesRegex(RuntimeError,'downstream'):
                with adapter.installed():raise RuntimeError('downstream')
        for name,function in funcs.items():self.assertIs(getattr(pilot,name),function)

    def test_reproduction_rejects_even_one_extra_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';out=root/'out';source.mkdir();out.mkdir()
            row=dict(condition='clean_age0',frame=5,sender_id='A',receiver_id='B',registration={'delta':[0,0,0]},metric_before={'xy_m':0},metric_after={'xy_m':0})
            raw=json.dumps(row)+'\n'
            for folder in (source,out):
                (folder/'frames.jsonl').write_text(raw,encoding='utf-8');(folder/'result.json').write_text('{}\n',encoding='utf-8')
            capture=dict(context={k:row[k] for k in ('condition','frame','sender_id','receiver_id')},**{k:row[k] for k in ('registration','metric_before','metric_after')})
            (out/'capture_frames.jsonl').write_text(json.dumps(capture)+'\n',encoding='utf-8')
            reference=dict(source_sha256={name:sha(source/name) for name in ('frames.jsonl','result.json')})
            self.assertEqual(check_reproduction(source,out,reference,1),1)
            (out/'frames.jsonl').write_text(raw+'\n',encoding='utf-8')
            with self.assertRaisesRegex(AssertionError,'bytes differ'):check_reproduction(source,out,reference,1)


if __name__=='__main__':unittest.main(verbosity=2)
