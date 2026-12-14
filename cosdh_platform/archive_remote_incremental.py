"""Read-only incremental evidence collection, standard library only.

No dataset/checkpoint traversal. Sources and existing inc* run evidence only.
Create a new archive; refuse overwrite, symlinks and files changed while reading.
"""
import argparse
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import sys
import tarfile

EXPECTED=['inc01_lossless_smoke','inc02_lossless_full','inc03_demand_smoke',
          'inc04_demand_full','inc05_ackloss_smoke','inc06_udp_smoke',
          'inc07_snapshot_export','inc08_udp_process_smoke','inc09_deadline_clean',
          'inc09_deadline_late','inc10_workload_audit','inc11_budget_replay','inc11_budget_diagnosis']
EVIDENCE_SUFFIXES={'.json','.jsonl','.csv','.log','.txt','.yaml','.yml'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parent))
    p.add_argument('--name',default='remote_incremental_evidence_2026-11-23')
    opt=p.parse_args();root=Path(opt.root).resolve()
    if Path(opt.name).name!=opt.name or opt.name in ('.','..'):raise ValueError('Simple archive name required')
    out=root/'baseline_archives'/opt.name
    if out.exists():raise FileExistsError('Use a new archive name: '+str(out))
    files=set()
    for path in root.iterdir():
        if path.is_file() and (path.suffix in {'.py','.txt','.json'} or (path.name.startswith('inc') and path.suffix=='.log')):
            files.add(path)
    runs=root/'runs';present=[]
    if runs.is_dir():
        for directory in sorted(runs.iterdir()):
            if not directory.is_dir() or not directory.name.startswith('inc'):continue
            if directory.is_symlink():raise ValueError('Refusing symlink run directory')
            present.append(directory.name)
            for path in directory.rglob('*'):
                if path.is_symlink():raise ValueError('Refusing symlink: '+str(path))
                if path.is_file() and path.suffix.lower() in EVIDENCE_SUFFIXES:files.add(path)
    if not present:raise ValueError('No inc* run directories; check --root')
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(root):raise ValueError('Unsafe archive path')
    packages={}
    for name in ('torch','torchvision','numpy','spconv','opencv-python','shapely'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    metadata=dict(root=str(root),python=sys.version,executable=sys.executable,
                  platform=platform.platform(),packages=packages,
                  present_runs=present,expected_runs_not_found=sorted(set(EXPECTED)-set(present)),
                  exclusions=['datasets','checkpoints','npy/npz feature arrays','large downloaded evidence archives'],
                  scope='Existing remote files only; not a rerun or claim of local/remote source equivalence',files=[])
    out.mkdir(parents=True);archive=out/(opt.name+'.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for path in sorted(files):
            before=path.stat();data=path.read_bytes();after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise RuntimeError('File changed during archive; leave partial archive unused: '+str(path))
            rel=path.relative_to(root).as_posix()
            entry=dict(path=rel,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
            metadata['files'].append(entry)
            info=tarfile.TarInfo('cosdh_platform/'+rel);info.size=len(data);info.mode=0o644
            tar.addfile(info,io.BytesIO(data))
        data=json.dumps(metadata,indent=2).encode('utf8')
        info=tarfile.TarInfo('evidence_manifest.json');info.size=len(data)
        tar.addfile(info,io.BytesIO(data))
    # Verify every archived file against the collected manifest.
    by_name={'cosdh_platform/'+r['path']:r for r in metadata['files']}
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            if member.name in by_name:
                digest=hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                if digest!=by_name[member.name]['sha256']:raise AssertionError('Archive verification failed')
    (out/'evidence_manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    (out/'archive_sha256.txt').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
    print(json.dumps(dict(status='REMOTE_EVIDENCE_ARCHIVED',files=len(files),archive=str(archive),
                          bytes=archive.stat().st_size,sha256=digest,
                          expected_runs_not_found=metadata['expected_runs_not_found']),indent=2))


if __name__=='__main__':main()
