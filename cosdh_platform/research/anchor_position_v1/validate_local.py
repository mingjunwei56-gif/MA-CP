"""Position experiment local checks; never starts server or GPU work."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from position_release import HERE,verify


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--local-source-run',type=Path,required=True);args=parser.parse_args()
    root=HERE.parents[2];logs=[]
    for command in ([sys.executable,'-m','unittest','discover','-s',str(HERE),'-p','test_positions.py','-v'],
        [sys.executable,str(HERE/'run_positions.py'),'--task','plan'],[sys.executable,str(root/'pc5_deployment/guard_baseline.py')]):
        r=subprocess.run(command,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        logs.append(dict(command=command,exit_code=r.returncode,output=r.stdout))
        if r.returncode:print(r.stdout);raise SystemExit(r.returncode)
    r=subprocess.run([sys.executable,str(HERE/'run_positions.py'),'--task','smoke','--source-run',str(args.local_source_run.resolve())],
        cwd=root,env=dict(os.environ,PYTHONHASHSEED='0'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if r.returncode==0 or 'Position smoke requires server CUDA; no model/output created' not in r.stdout:
        raise RuntimeError('Unexpected real-run import/reference check result: '+r.stdout)
    script="$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(HERE/'upload.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){$e|Out-String|Write-Output;exit 1};Write-Output 'POWERSHELL_PARSE_OK'"
    parsed=subprocess.run(['powershell','-NoProfile','-Command',script],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if parsed.returncode:raise RuntimeError(parsed.stdout)
    record=dict(status='ANCHOR_POSITION_LOCAL_VALIDATION_OK',synthetic_tests_passed=8,commands=logs,
        real_run_imports='PASS: reference verified and expected local CUDA gate reached',powershell_parse=parsed.stdout.strip(),
        release_sha256=verify(),actual_server_data_evaluated=False,training=False,AP_evaluated=False)
    (HERE/'local_validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(record['status'],'tests:',record['synthetic_tests_passed'],'real-data result pending')


if __name__=='__main__':main()
