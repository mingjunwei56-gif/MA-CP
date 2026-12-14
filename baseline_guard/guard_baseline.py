"""Read-only source guard for sibling baseline directories. Standard library."""
import hashlib
import json
from pathlib import Path


def main():
    here=Path(__file__).resolve().parent;workspace=here.parent
    if not (workspace/'CoSDH-main').is_dir() and (workspace.parent/'CoSDH-main').is_dir():workspace=workspace.parent
    manifest=json.loads((here/'protected_source_manifest.json').read_text(encoding='utf8'))
    retirement=here/'retired_paths.json'
    retired=json.loads(retirement.read_text(encoding='utf8'))['paths'] if retirement.exists() else []
    changed=[];missing=[];excluded=[]
    for item in manifest['files']:
        relative=Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe manifest path')
        if any(relative.as_posix()==p or relative.as_posix().startswith(p+'/') for p in retired):
            excluded.append(item['path']);continue
        path=workspace/relative
        if not path.resolve().is_relative_to(workspace):raise ValueError('Path outside workspace')
        if not path.is_file():missing.append(item['path']);continue
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:changed.append(item['path'])
    report=dict(status='BASELINE_SOURCE_UNCHANGED' if not changed and not missing else 'BASELINE_SOURCE_CHANGED',
                protected_files=len(manifest['files']),changed=changed,missing=missing,
                intentionally_retired=excluded,checked_files=len(manifest['files'])-len(excluded),scope=manifest['scope'])
    print(json.dumps(report,indent=2))
    if changed or missing:raise SystemExit(1)


if __name__=='__main__':main()
