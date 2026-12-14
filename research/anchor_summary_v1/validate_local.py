"""Reproducible local checks; this never starts server work or a GPU model."""
import json
from pathlib import Path
import subprocess
import sys

from release import HERE,ROOT,sha,verify


def main():
    commands=[
        [sys.executable,'-m','unittest','discover','-s',str(HERE),'-p','test_anchors.py','-v'],
        [sys.executable,str(HERE/'run_geometry.py'),'--task','plan'],
        [sys.executable,str(ROOT/'pc5_deployment/guard_baseline.py')],
    ]
    logs=[]
    for command in commands:
        result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        logs.append(dict(command=command,exit_code=result.returncode,output=result.stdout))
        if result.returncode:
            print(result.stdout)
            raise SystemExit(result.returncode)
    manifest=verify()
    # Parse PowerShell without executing scp, remote commands or installation.
    script=" $t=$null; $e=$null; [System.Management.Automation.Language.Parser]::ParseFile('"+str(HERE/'upload.ps1')+"',[ref]$t,[ref]$e) | Out-Null; if ($e.Count) { $e | Out-String | Write-Output; exit 1 }; Write-Output 'POWERSHELL_PARSE_OK'"
    parsed=subprocess.run(['powershell','-NoProfile','-Command',script],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if parsed.returncode:
        raise RuntimeError(parsed.stdout)
    record=dict(status='ANCHOR_SUMMARY_LOCAL_VALIDATION_OK',tests=14,release_sha256=manifest,
        commands=logs,powershell_parse=parsed.stdout.strip(),
        actual_cuda_data_evaluated=False,AP_evaluated=False,
        scope='Local synthetic codec/registration and original forward AST with component substitutes. Not real-data performance or network validation.')
    (HERE/'local_validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(record['status'],'tests:',record['tests'],'original source unchanged; server data not evaluated')


if __name__=='__main__':
    main()
