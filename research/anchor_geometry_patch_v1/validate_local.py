import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from patch_release import HERE, ROOT, verify, sha


def main():
    logs = []
    for cmd in ([sys.executable, '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_patches.py', '-v'],
                [sys.executable, str(ROOT / 'pc5_deployment/guard_baseline.py')],
                [sys.executable, str(HERE.parent / 'anchor_reliability_data_v1/data_release.py')]):
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        logs.append(dict(command=cmd, returncode=r.returncode, output=r.stdout))
        if r.returncode: raise RuntimeError(r.stdout)
    script = "$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('" + str(HERE / 'upload.ps1') + "',[ref]$t,[ref]$e)|Out-Null;if($e.Count){$e|Out-String|Write-Output;exit 1};Write-Output 'POWERSHELL_PARSE_OK'"
    r = subprocess.run(['powershell', '-NoProfile', '-Command', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    if r.returncode: raise RuntimeError(r.stdout)
    with tempfile.TemporaryDirectory(prefix='patch_capture_gate_') as tmp:
        ref = Path(tmp) / 'reference'; ref.mkdir()
        names = ('observables.jsonl', 'labels.jsonl', 'observations.zip', 'evaluation_only.zip', 'feature_schema.json', 'plan.json', 'provenance.json')
        for name in names: (ref / name).write_bytes(b'synthetic-preflight-only')
        (ref / 'plan.json').write_text(json.dumps(dict(conditions=['clean', 'pose_mixture'], age_frames=0, official_test_sampled=False)), encoding='utf-8')
        (ref / 'result.json').write_text(json.dumps(dict(status='RELIABILITY_SCENE_DATA_PILOT_COMPLETED', training=False, AP_evaluated=False,
            official_test_sampled=False, files_sha256={n: sha(ref / n) for n in names})), encoding='utf-8')
        out = Path(tmp) / 'capture'
        gated = subprocess.run([sys.executable, str(HERE / 'capture.py'), '--reference-run', str(ref), '--output-dir', str(out)],
            env=dict(os.environ, PYTHONHASHSEED='0'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        if gated.returncode == 0 or 'Geometry capture requires server CUDA; no output/model created' not in gated.stdout or out.exists():
            raise RuntimeError('Unexpected local CUDA/side-effect gate: ' + gated.stdout)
    record = dict(status='GEOMETRY_PATCH_LOCAL_VALIDATION_OK', tests=9, records=logs, powershell_parse=r.stdout.strip(), source_sha256=verify(),
                  local_cuda_no_output_gate='PASS synthetic reference', real_model_capture=False, training=False, AP_evaluated=False)
    (HERE / 'local_validation.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(record['status'], 'tests:', record['tests'], 'real-model identity pending server')


if __name__ == '__main__': main()
