import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from analysis_release import HERE, ROOT, verify, sha
from test_analysis import fixture


def run(command):
    r = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='utf-8'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf-8', errors='replace')
    if r.returncode: raise RuntimeError(r.stdout)
    return dict(command=command, exit_code=r.returncode, output=r.stdout)


def main():
    logs = [run([sys.executable, '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_analysis.py', '-v']),
            run([sys.executable, str(ROOT / 'pc5_deployment/guard_baseline.py')])]
    with tempfile.TemporaryDirectory(prefix='reliability_analysis_') as tmp:
        work = Path(tmp); source = work / 'source'; source.mkdir(); fixture(source)
        before = {p.name: sha(p) for p in source.iterdir()}
        logs.append(run([sys.executable, str(HERE / 'analyze.py'), '--input-run', str(source), '--output-dir', str(work / 'report')]))
        report = json.loads((work / 'report/result.json').read_text(encoding='utf-8'))
        assert report['sample_count'] == 6 and all(report['checks'].values())
        assert before == {p.name: sha(p) for p in source.iterdir()}
        assert (work / 'report/diagnosis.txt').is_file()
    for name in ('download_analyze.ps1', 'upload.ps1'):
        script = "$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('" + str(HERE / name) + "',[ref]$t,[ref]$e)|Out-Null;if($e.Count){$e|Out-String|Write-Output;exit 1};Write-Output 'POWERSHELL_PARSE_OK'"
        logs.append(run(['powershell', '-NoProfile', '-Command', script]))
    record = dict(status='RELIABILITY_ANALYSIS_LOCAL_VALIDATION_OK', synthetic_tests_passed=8, production_cli='PASS synthetic6rows',
                  source_evidence_unchanged=True, commands=logs, release_sha256=verify(), real_pilot_analyzed=False,
                  training=False, thresholds_changed=False, AP_evaluated=False)
    (HERE / 'local_validation.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(record['status'], 'tests:', record['synthetic_tests_passed'], 'real pilot download pending')


if __name__ == '__main__': main()
