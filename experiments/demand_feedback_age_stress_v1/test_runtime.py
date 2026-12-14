"""Regression tests for visibility overrides, failed preflight and status reporting."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from runtime_check import DEFAULT_GPU,evaluation_env,probe,run_preflight
import status

def fake_torch(cuda_build='12.6',available=True,operation_error=False):
    class Value:
        def __add__(self,number):return self
        def item(self):return 2.
    def ones(*args,**kwargs):
        if operation_error:raise RuntimeError('synthetic context failure')
        return Value()
    return SimpleNamespace(__version__='test',version=SimpleNamespace(cuda=cuda_build),ones=ones,
        cuda=SimpleNamespace(is_available=lambda:available,device_count=lambda:int(available),synchronize=lambda:None,get_device_name=lambda index:'test GPU'))

class Tests(unittest.TestCase):
    def test_default_historical_gpu_only_when_visibility_absent(self):
        self.assertEqual(evaluation_env(environ={})['CUDA_VISIBLE_DEVICES'],DEFAULT_GPU)
    def test_inherited_and_explicit_gpu_are_not_overwritten(self):
        self.assertEqual(evaluation_env(environ={'CUDA_VISIBLE_DEVICES':'GPU-other'})['CUDA_VISIBLE_DEVICES'],'GPU-other')
        self.assertEqual(evaluation_env('1',{'CUDA_VISIBLE_DEVICES':'0'})['CUDA_VISIBLE_DEVICES'],'1')
        self.assertEqual(evaluation_env(environ={'CUDA_VISIBLE_DEVICES':''})['CUDA_VISIBLE_DEVICES'],'')
    def test_cpu_only_build_gives_specific_failure(self):
        report=probe(fake_torch(None,False),{'CUDA_VISIBLE_DEVICES':DEFAULT_GPU},False)
        self.assertEqual(report['status'],'CUDA_PREFLIGHT_FAILED');self.assertIn('CPU-only',report['errors'][0]);self.assertIn('python',report)
    def test_cuda_false_does_not_guess_exact_driver_or_uuid_cause(self):
        report=probe(fake_torch(available=False),{'CUDA_VISIBLE_DEVICES':'GPU-missing'},False)
        self.assertEqual(report['status'],'CUDA_PREFLIGHT_FAILED');self.assertIn('exact cause is not established',report['errors'][0]);self.assertEqual(report['cuda_visible_devices'],'GPU-missing')
    def test_enumeration_success_context_failure_still_fails(self):
        report=probe(fake_torch(operation_error=True),{},False)
        self.assertTrue(report['cuda_available']);self.assertEqual(report['status'],'CUDA_PREFLIGHT_FAILED');self.assertIn('context failure',report['errors'][0])
    def test_working_probe_requires_successful_operation(self):
        report=probe(fake_torch(),{},False)
        self.assertEqual(report['status'],'CUDA_PREFLIGHT_OK');self.assertEqual(report['cuda_probe_value'],2.)
    def test_failed_child_preflight_raises_before_background_launch(self):
        env=evaluation_env('0',{})
        with patch('runtime_check.subprocess.run',return_value=SimpleNamespace(returncode=2)) as child:
            with self.assertRaisesRegex(RuntimeError,'no background evaluation launched'):run_preflight(env,'diagnostic.json')
            self.assertEqual(child.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'0')
    def test_legacy_failed_suite_is_reported_as_failed(self):
        with tempfile.TemporaryDirectory() as folder:
            here=Path(folder);runs=here/'runs';runs.mkdir();out=runs/'all_1';out.mkdir();log=runs/'all_1.log'
            log.write_text('Traceback (most recent call last):\nRuntimeError: smoke failed\n',encoding='utf-8')
            (runs/'launch_all_1.json').write_text(json.dumps(dict(pid=123,output=str(out),log=str(log))),encoding='utf-8')
            capture=io.StringIO()
            with patch.object(status,'HERE',here),contextlib.redirect_stdout(capture):status.main()
            self.assertIn('FAILED: evaluation stopped',capture.getvalue());self.assertNotIn('no periodic progress yet',capture.getvalue())
if __name__=='__main__':unittest.main(verbosity=2)
