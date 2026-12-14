"""Probe the selected CUDA environment in a fresh process before launching work."""
import argparse
import json
import os
import subprocess
import sys

DEFAULT_GPU='GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7'

def evaluation_env(gpu=None,environ=None):
    env=dict(os.environ if environ is None else environ)
    # Preserve even an explicitly empty inherited setting: do not silently move GPUs.
    selected=gpu if gpu is not None else env.get('CUDA_VISIBLE_DEVICES',DEFAULT_GPU)
    if not isinstance(selected,str):raise ValueError('GPU selection must be a string')
    env.update(CUDA_VISIBLE_DEVICES=selected,PYTHONHASHSEED='0',MPLBACKEND='Agg')
    return env

def probe(torch_module=None,env=None,system_query=True):
    env=os.environ if env is None else env
    report=dict(python=sys.executable,conda_env=env.get('CONDA_DEFAULT_ENV'),
        cuda_visible_devices=env.get('CUDA_VISIBLE_DEVICES','<unset>'),cuda_device_order=env.get('CUDA_DEVICE_ORDER','<unset>'),
        status='CUDA_PREFLIGHT_FAILED',errors=[])
    if system_query:
        try:
            result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
            report['nvidia_smi']=dict(returncode=result.returncode,stdout=result.stdout.strip(),stderr=result.stderr.strip())
        except (OSError,subprocess.TimeoutExpired) as error:report['nvidia_smi']=dict(error=str(error))
    try:
        if torch_module is None:
            import torch as torch_module
        report.update(torch_version=str(torch_module.__version__),torch_cuda_build=torch_module.version.cuda,
            cuda_available=bool(torch_module.cuda.is_available()),cuda_device_count=int(torch_module.cuda.device_count()))
        if not report['torch_cuda_build']:report['errors'].append('This Python imports a CPU-only PyTorch build.')
        if not report['cuda_available']:
            report['errors'].append('CUDA unavailable in this Python with the selected visibility. Check interpreter, GPU UUID and driver/container access; the exact cause is not established by this boolean.')
        if report['cuda_available']:
            # Exercise context creation and a tiny operation, not only enumeration.
            value=torch_module.ones(1,device='cuda')
            report['cuda_probe_value']=float((value+1).item());torch_module.cuda.synchronize()
            report['visible_device0_name']=torch_module.cuda.get_device_name(0)
            if report['cuda_probe_value']!=2.:report['errors'].append('Unexpected CUDA probe result.')
    except Exception as error:report['errors'].append(type(error).__name__+': '+str(error))
    if not report['errors']:report['status']='CUDA_PREFLIGHT_OK'
    return report

def require_cuda():
    report=probe()
    if report['status']!='CUDA_PREFLIGHT_OK':raise RuntimeError('CUDA preflight failed before dataset/model evaluation: '+json.dumps(report,ensure_ascii=False))
    return report

def run_preflight(env,output=None):
    # New process ensures CUDA_VISIBLE_DEVICES takes effect before torch import.
    command=[sys.executable,'-u',os.path.abspath(__file__)]
    if output is not None:command+=['--output',str(output)]
    result=subprocess.run(command,env=env)
    if result.returncode:raise RuntimeError('CUDA preflight failed; no background evaluation launched. Diagnostic: '+str(output))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output');args=parser.parse_args()
    report=probe();body=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        from pathlib import Path
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8') as stream:stream.write(body+'\n')
    print(body,flush=True)
    if report['status']!='CUDA_PREFLIGHT_OK':raise SystemExit(2)
if __name__=='__main__':main()
