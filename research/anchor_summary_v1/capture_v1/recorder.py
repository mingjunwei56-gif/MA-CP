"""Read-only instrumentation around the immutable v1 runner/registration.

Profile the ORIGINAL register return frame to observe its actual correspondence
indices and final refit mask. Do not reconstruct RANSAC or substitute decisions.
Clean transforms enter only the post-registration metric recorder.
"""
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_STORED

import numpy as np


def observed_call(function, *args, **kwargs):
    if sys.getprofile() is not None:
        raise RuntimeError('Serial capture requires no existing Python profiler')
    captured = {}
    def profile(frame, event, value):
        if frame.f_code is function.__code__ and event == 'return':
            for key in ('sx','sd','tx','td','initial','matches','best','a','b'):
                if key in frame.f_locals:
                    captured[key] = np.array(frame.f_locals[key], copy=True)
    sys.setprofile(profile)
    try:
        result = function(*args, **kwargs)
    finally:
        sys.setprofile(None)
    return result, captured


class CaptureAdapter:
    def __init__(self, pilot, output, context):
        self.pilot, self.output, self.context = pilot, Path(output), context
        self.original = {name:getattr(pilot,name) for name in ('extract','register','encode_correction','pose_error')}
        self.pending = None
        self.archive = self.log = None
        self.count = 0
        self.geometry = None

    @contextmanager
    def installed(self):
        if self.pending is not None or self.archive is not None:
            raise RuntimeError('Non-reentrant record adapter')
        try:
            for name in self.original:
                setattr(self.pilot,name,getattr(self,name))
            yield self
            if self.pending is not None:
                raise AssertionError('Incomplete post-registration metric observation')
        finally:
            for name,function in self.original.items():
                setattr(self.pilot,name,function)
            if self.archive is not None:
                self.archive.close()
            if self.log is not None:
                self.log.close()

    def extract(self, model, batch):
        feature = self.original['extract'](model,batch)
        self.geometry = dict(feature_shape=list(feature.shape),feature_dtype=str(feature.dtype),
            voxel_size=list(model.voxel_size),scatter_nx=int(model.scatter.nx),scatter_ny=int(model.scatter.ny))
        return feature

    def register(self, *args, **kwargs):
        if self.pending is not None:
            raise AssertionError('Previous correspondence record not completed')
        # The registered function sees the exact original arguments. Its output
        # is already determined before any caller-local logging is performed.
        output, arrays = observed_call(self.original['register'],*args,**kwargs)
        context = self.context(sys._getframe(1))
        self.pending = dict(arrays=arrays,audit=output[1],context=context,
            returned_transform=np.array(output[0],copy=True),metric_calls=0)
        return output

    def encode_correction(self, *args, **kwargs):
        result = self.original['encode_correction'](*args,**kwargs)
        if self.pending is None or 'response' in self.pending:
            raise AssertionError('Unexpected correction packet lifecycle')
        self.pending['response'] = result
        return result

    def pose_error(self, estimate, truth):
        result = self.original['pose_error'](estimate,truth)
        if self.pending is None:
            raise AssertionError('Metrics observed without completed registration')
        pending = self.pending
        call = pending['metric_calls']
        if call == 0:
            # Explicit evaluation-only capture AFTER the algorithm has returned.
            pending['evaluation_clean_transform'] = np.array(truth,copy=True)
            pending['metric_before'] = dict(result)
            pending['metric_initial'] = np.array(estimate,copy=True)
        elif call == 1:
            if not np.array_equal(truth,pending['evaluation_clean_transform']):
                raise AssertionError('Evaluation transform changed between metric calls')
            pending['metric_after'] = dict(result)
            pending['decoded_corrected_transform'] = np.array(estimate,copy=True)
            self.write_record(pending)
            self.pending = None
        else:
            raise AssertionError('Unexpected metric-call count')
        pending['metric_calls'] += 1
        return result

    def write_record(self, pending):
        if self.archive is None:
            # The immutable runner has already created its new output directory.
            self.archive = ZipFile(self.output/'correspondences.zip','x',compression=ZIP_STORED)
            self.log = (self.output/'capture_frames.jsonl').open('x',encoding='utf-8')
        arrays = dict(pending['arrays'])
        context = dict(pending['context'])
        raw_xy, raw_desc = context.pop('receiver_raw_anchors')
        arrays.update(receiver_raw_xy=np.array(raw_xy,copy=True),receiver_raw_desc=np.array(raw_desc,copy=True),
            evaluation_only_clean_transform=pending['evaluation_clean_transform'],
            original_returned_transform=pending['returned_transform'],
            actual_decoded_corrected_transform=pending['decoded_corrected_transform'])
        if not np.array_equal(arrays['initial'],pending['metric_initial']):
            raise AssertionError('Registration and metric initial matrices differ')
        matches = arrays['matches']
        if matches.ndim != 2 or matches.shape[1] != 2:
            raise AssertionError('Unexpected original correspondence indices')
        final_fit = 'proposed_delta' in pending['audit']
        if final_fit:
            if 'best' not in arrays or arrays['best'].shape != (len(matches),) or int(arrays['best'].sum()) != pending['audit']['inliers']:
                raise AssertionError('Original refit mask/inlier audit mismatch')
        # best is the actual original local variable. On early returns it is
        # absent or a provisional consensus, not an accepted-fit inlier mask.
        if 'best' not in arrays:
            arrays['best'] = np.zeros(len(matches),dtype=bool)
        arrays['actual_refit_inlier_mask'] = arrays['best'].copy() if final_fit else np.zeros(len(matches),dtype=bool)
        stream = BytesIO()
        np.savez_compressed(stream,**arrays)
        member = f'{self.count:06d}.npz'
        self.archive.writestr(member,stream.getvalue())
        response_member = f'{self.count:06d}_correction.bin'
        self.archive.writestr(response_member,pending['response'])
        record = dict(context=context,local_feature_geometry=self.geometry,
            arrays_member=member,actual_correction_packet_member=response_member,
            actual_original_final_fit_available=final_fit,registration=pending['audit'],
            metric_before=pending['metric_before'],metric_after=pending['metric_after'],
            scope='Offline debug evidence only; clean transform captured after register returns, never supplied to matching or gates. Debug archive is not an on-air message.')
        self.log.write(json.dumps(record,allow_nan=False)+'\n')
        self.count += 1
