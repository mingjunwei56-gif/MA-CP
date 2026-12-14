"""Observer-only local validation and immutable baseline guard."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from capture_release import HERE,PARENT,verify


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--local-source-run',type=Path,required=True)
    args=parser.parse_args()
    root=HERE.parents[3]
    logs=[]
    commands=[
        [sys.executable,'-m','unittest','discover','-s',str(HERE),'-p','test_recorder.py','-v'],
        [sys.executable,str(HERE/'run_capture.py'),'--task','plan'],
        [sys.executable,str(root/'baseline_guard/guard_baseline.py')]]
    for command in commands:
        result=subprocess.run(command,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        logs.append(dict(command=command,exit_code=result.returncode,output=result.stdout))
        if result.returncode:
            print(result.stdout);raise SystemExit(result.returncode)
    # Exercise source evidence checks and all real-run imports on local CPU.
    # The real CUDA gate must stop before creating output or executing a model.
    result=subprocess.run([sys.executable,str(HERE/'run_capture.py'),'--task','smoke','--source-run',str(args.local_source_run.resolve())],
        cwd=root,env=dict(os.environ,PYTHONHASHSEED='0'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if result.returncode==0 or 'Real-data smoke requires the server cosdh CUDA environment' not in result.stdout:
        raise RuntimeError('Unexpected real-run import/CUDA gate: '+result.stdout)
    script="$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(HERE/'upload.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){$e|Out-String|Write-Output;exit 1};Write-Output 'POWERSHELL_PARSE_OK'"
    parsed=subprocess.run(['powershell','-NoProfile','-Command',script],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if parsed.returncode:raise RuntimeError(parsed.stdout)
    record=dict(status='ANCHOR_CAPTURE_LOCAL_VALIDATION_OK',synthetic_tests_passed=8,commands=logs,
        real_run_imports='PASS: expected local CUDA gate before model execution',powershell_parse=parsed.stdout.strip(),
        release_sha256=verify(),actual_CUDA_data_evaluated=False,AP_evaluated=False)
    (HERE/'local_validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(record['status'],'tests:',record['synthetic_tests_passed'],'server reproduction pending')


if __name__=='__main__':main()
