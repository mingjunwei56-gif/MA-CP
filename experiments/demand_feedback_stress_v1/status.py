"""Read current progress; do not equate process launch with completion."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    launches=sorted((HERE/'runs').glob('launch_all_*.json'))
    if not launches:print('No demand-feedback stress launch found.');return
    launch=json.loads(launches[-1].read_text(encoding='utf-8'));out=Path(launch['output']);print('PID:',launch['pid'],'output:',out)
    for stage in ('smoke','evaluate'):
        result=out/stage/'result.json';progress=out/stage/'progress.json'
        if result.is_file():
            data=json.loads(result.read_text(encoding='utf-8'));print(stage,data['status'],'frames:',data['completed_frames'])
        elif progress.is_file():
            try:
                data=json.loads(progress.read_text(encoding='utf-8'));print(stage,'running frames:',data['completed_frames'],'/',data['total_frames'])
            except json.JSONDecodeError:print(stage,'progress file being updated; run status again')
        else:print(stage,'not completed; no periodic progress yet')
    logs=sorted(out.glob('*.log'),key=lambda p:p.stat().st_mtime)
    if logs:print('Latest task log:',logs[-1]);print('\n'.join(logs[-1].read_text(errors='replace').splitlines()[-5:]))
    mainlog=Path(launch['log'])
    if mainlog.is_file():print('Suite log tail:');print('\n'.join(mainlog.read_text(errors='replace').splitlines()[-8:]))
    print('Final pipeline marker:',(out/'pipeline_result.json').is_file())
if __name__=='__main__':main()
