import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    logs = []
    for command in ([sys.executable, '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_linear.py', '-v'],
                    [sys.executable, str(ROOT / 'pc5_deployment/guard_baseline.py')]):
        r = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        logs.append(dict(command=command, returncode=r.returncode, output=r.stdout))
        if r.returncode: raise RuntimeError(r.stdout)
    (HERE / 'local_validation.json').write_text(json.dumps(dict(status='LINEAR_GUARD_LOCAL_VALIDATION_OK', tests=8,
        records=logs, scope='Synthetic regression/leakage/gate checks and original source guard, not task-AP validation.'), indent=2) + '\n', encoding='utf-8')
    print('LINEAR_GUARD_LOCAL_VALIDATION_OK tests: 8')


if __name__ == '__main__': main()
