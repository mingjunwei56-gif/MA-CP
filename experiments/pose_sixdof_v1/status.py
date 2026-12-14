"""Read latest launch evidence and progress without modifying experiments."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent


def main():
    launches=sorted((HERE/'runs').glob('launch_all_*.json'))
    if not launches:print('No six-DOF launch record found.');return
    launch=json.loads(launches[-1].read_text(encoding='utf-8'));out=Path(launch['output']);log=Path(launch['log'])
    print('PID:',launch['pid'],'output:',out)
    for stage,expected in (('smoke',11),('full',28)):
        partial=out/stage/'partial_results.json';summary=out/stage/'suite_result.json'
        count=len(json.loads(partial.read_text(encoding='utf-8'))) if partial.is_file() else 0
        print(stage,'completed_cases:',count,'/',expected,'status:',json.loads(summary.read_text(encoding='utf-8'))['status'] if summary.is_file() else 'NOT_COMPLETED')
    if log.is_file():
        print('Last suite log lines:');print('\n'.join(log.read_text(errors='replace').splitlines()[-8:]))
    active=sorted(out.glob('*/*.log'),key=lambda p:p.stat().st_mtime)
    if active:
        print('Latest case:',active[-1]);print('\n'.join(active[-1].read_text(errors='replace').splitlines()[-5:]))
    print('Final pipeline marker:',(out/'pipeline_result.json').is_file())


if __name__=='__main__':main()
