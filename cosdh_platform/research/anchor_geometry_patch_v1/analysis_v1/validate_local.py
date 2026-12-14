import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from analysis_release import HERE, ROOT, verify, sha
from test_shape import capture_fixture


def run(cmd):
    r=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if r.returncode:raise RuntimeError(r.stdout)
    return dict(command=cmd,returncode=r.returncode,output=r.stdout)


def main():
    logs=[run([sys.executable,'-m','unittest','discover','-s',str(HERE),'-p','test_shape.py','-v']),
        run([sys.executable,str(ROOT/'baseline_guard/guard_baseline.py')]),
        run([sys.executable,str(HERE.parent/'patch_release.py')])]
    with tempfile.TemporaryDirectory(prefix='shape_analysis_cli_') as tmp:
        work=Path(tmp); capture=work/'capture';capture.mkdir();capture_fixture(capture)
        before={str(p.relative_to(capture)):sha(p) for p in capture.rglob('*') if p.is_file()}
        logs.append(run([sys.executable,str(HERE/'run_shape_analysis.py'),'--input-capture',str(capture),'--output-dir',str(work/'report')]))
        result=json.loads((work/'report/result.json').read_text(encoding='utf-8'))
        if result['samples']!=6 or result['original_bitwise_verified_samples']!=6:raise AssertionError('Production synthetic CLI failed')
        if before!={str(p.relative_to(capture)):sha(p) for p in capture.rglob('*') if p.is_file()}:raise AssertionError('Input changed')
    script="$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(HERE/'download_analyze.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){$e|Out-String|Write-Output;exit 1};Write-Output 'POWERSHELL_PARSE_OK'"
    logs.append(run(['powershell','-NoProfile','-Command',script]))
    record=dict(status='SHAPE_ANALYSIS_LOCAL_VALIDATION_OK',tests=8,production_cli='PASS synthetic six samples / three roles',records=logs,
        source_sha256=verify(),real_capture_analyzed=False,training=False,AP_evaluated=False)
    (HERE/'local_validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(record['status'],'tests:',record['tests'],'real capture download pending')


if __name__=='__main__':main()
