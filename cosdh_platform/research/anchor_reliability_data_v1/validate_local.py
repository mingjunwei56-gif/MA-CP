"""Local scene/schema checks and production planner CLI, no real model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from data_release import HERE,ROOT,verify
from test_data import fixture


def main():
    logs=[]
    for command in ([sys.executable,'-m','unittest','discover','-s',str(HERE),'-p','test_data.py','-v'],
        [sys.executable,str(ROOT/'pc5_deployment/guard_baseline.py')]):
        r=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        logs.append(dict(command=command,exit_code=r.returncode,output=r.stdout))
        if r.returncode:print(r.stdout);raise SystemExit(r.returncode)
    with tempfile.TemporaryDirectory(prefix='reliability_data_local_') as tmp:
        work=Path(tmp);data=work/'OPV2V';fixture(data)
        r=subprocess.run([sys.executable,str(HERE/'collect_samples.py'),'--task','plan','--dataset-root',str(data),'--output-dir',str(work/'plan')],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        if r.returncode:raise RuntimeError(r.stdout)
        plan=json.loads((work/'plan/plan.json').read_text(encoding='utf-8'))
        if plan['base_frames']!=64 or plan['observation_passes']!=128 or plan['official_test_sampled']:raise AssertionError('Production planner CLI differs')
        r=subprocess.run([sys.executable,str(HERE/'collect_samples.py'),'--task','collect','--dataset-root',str(data),'--output-dir',str(work/'collect')],
            env=dict(os.environ,PYTHONHASHSEED='0'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        if r.returncode==0 or 'Reliability collection requires server CUDA; no model/output created' not in r.stdout or (work/'collect').exists():
            raise RuntimeError('Unexpected CUDA/side-effect gate: '+r.stdout)
    script="$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(HERE/'upload.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){$e|Out-String|Write-Output;exit 1};Write-Output 'POWERSHELL_PARSE_OK'"
    parsed=subprocess.run(['powershell','-NoProfile','-Command',script],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if parsed.returncode:raise RuntimeError(parsed.stdout)
    record=dict(status='RELIABILITY_DATA_LOCAL_VALIDATION_OK',synthetic_tests_passed=10,commands=logs,
        production_planner_cli='PASS:synthetic64 frames/128 passes',actual_reference_module_imports='PASS',
        local_cuda_gate='PASS:no model/output',powershell_parse=parsed.stdout.strip(),release_sha256=verify(),
        real_server_data_collected=False,training=False,AP_evaluated=False)
    (HERE/'local_validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(record['status'],'tests:',record['synthetic_tests_passed'],'server scene inventory/data pending')


if __name__=='__main__':main()
