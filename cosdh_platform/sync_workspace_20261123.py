"""Snapshot/restore canonical platform code and experiment files, hash verified.

Authority: current remote workspace. Local conflicting/extra canonical files are
moved into an explicit development backup before restore. No recursive deletion.
Dataset/checkpoint/reference evidence and caches are outside canonical scope.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import time
import zipfile

ROOT_SUFFIXES={'.py','.txt','.json','.csv','.log','.npy','.npz','.yaml','.yml'}
DIRECTORIES=('runs','legacy_probes')


def safe(root,relative):
    p=PurePosixPath(relative)
    if p.is_absolute() or '..' in p.parts or '\\' in relative or ':' in relative:
        raise ValueError('Unsafe relative path: '+relative)
    target=root.joinpath(*p.parts)
    if not target.resolve().is_relative_to(root):raise ValueError('Path escapes workspace')
    return target


def scoped(relative):
    p=PurePosixPath(relative)
    return (len(p.parts)==1 and p.suffix.lower() in ROOT_SUFFIXES) or (len(p.parts)>1 and p.parts[0] in DIRECTORIES and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo'))


def inventory(root):
    result={}
    paths=[p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ROOT_SUFFIXES]
    for name in DIRECTORIES:
        directory=root/name
        if directory.is_symlink():raise ValueError('Symlink canonical directory')
        if directory.exists():paths.extend(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo'))
    for path in sorted(paths):
        rel=path.relative_to(root).as_posix();safe(root,rel)
        if path.is_symlink():raise ValueError('Symlink file refused: '+rel)
        before=path.stat();digest=hashlib.sha256(path.read_bytes()).hexdigest();after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('File changing: '+rel)
        result[rel]=dict(bytes=after.st_size,sha256=digest)
    return result


def export(root,token):
    if Path(token).name!=token or token in ('.','..'):raise ValueError('Simple token required')
    dest=root/'sync_transfers'/token
    if dest.exists():raise FileExistsError(dest)
    records=inventory(root)
    if not any(name.startswith('runs/') for name in records):raise ValueError('No experiment files found')
    dest.mkdir(parents=True)
    manifest=dict(protocol='platform-sync-v1',root=str(root),created_unix=time.time(),files=records,
        canonical_scope='Root py/txt/json/csv/log/npy/npz/yaml/yml; runs and legacy_probes recursively, excluding Python bytecode',
        exclusions=['upstream CoSDH source','datasets','checkpoints','downloaded reference evidence','wheelhouse','baseline_archives','sync_transfers','versions','Python environments'])
    package=dest/'workspace.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        for rel,record in records.items():
            data=safe(root,rel).read_bytes()
            if hashlib.sha256(data).hexdigest()!=record['sha256']:raise ValueError('File changed: '+rel)
            z.writestr('payload/'+rel,data)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    if inventory(root)!=records:raise ValueError('Workspace changed while exporting; do not use package')
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    digest=hashlib.sha256(package.read_bytes()).hexdigest()
    (dest/'workspace.sha256').write_text(digest+'  workspace.zip\n',encoding='ascii')
    print(json.dumps(dict(status='EXPORT_VERIFIED',files=len(records),package=str(package),sha256=digest),indent=2))


def restore(root,package,hashfile,token):
    if Path(token).name!=token or token in ('.','..'):raise ValueError('Simple token required')
    expected=hashfile.read_text().split()[0]
    if hashlib.sha256(package.read_bytes()).hexdigest()!=expected:raise ValueError('Downloaded ZIP hash mismatch')
    backup=root/'versions'/('local_development_before_sync_'+token)
    if backup.exists():raise FileExistsError(backup)
    with zipfile.ZipFile(package) as z:
        manifest=json.loads(z.read('manifest.json'));records=manifest['files']
        if manifest.get('protocol')!='platform-sync-v1':raise ValueError('Unexpected sync protocol')
        for rel,record in records.items():
            safe(root,rel)
            if not scoped(rel):raise ValueError('File outside scope: '+rel)
            data=z.read('payload/'+rel)
            if len(data)!=record['bytes'] or hashlib.sha256(data).hexdigest()!=record['sha256']:raise ValueError('Corrupt payload')
        local=inventory(root);backup.mkdir(parents=True)
        # Preserve ALL current canonical files, including unchanged ones, for provenance.
        with zipfile.ZipFile(backup/'local_before_sync.zip','w',zipfile.ZIP_DEFLATED) as old:
            for rel in local:old.write(safe(root,rel),rel)
            old.writestr('manifest.json',json.dumps(dict(files=local),indent=2))
        changed=[];extra=[]
        for rel in local:
            if rel not in records or local[rel]!=records[rel]:
                source=safe(root,rel);dest=backup/'preserved_files'/rel
                # Verify both final targets remain inside intended workspace before move.
                if not source.resolve().is_relative_to(root) or not dest.resolve().is_relative_to(root):raise ValueError('Unsafe move')
                dest.parent.mkdir(parents=True,exist_ok=True);source.rename(dest)
                (extra if rel not in records else changed).append(rel)
        for rel in records:
            target=safe(root,rel)
            if rel in local and local[rel]==records[rel]:continue
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read('payload/'+rel))
    actual=inventory(root)
    if actual!=records:raise AssertionError('Restored canonical workspace differs')
    report=dict(status='LOCAL_MATCHES_REMOTE_SNAPSHOT',files=len(actual),
        changed_files_preserved=changed,local_only_files_preserved=extra,
        backup=str(backup),note='Development files preserved outside canonical scope; no algorithm changes uploaded. Remote live verification still required.')
    (backup/'restore_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    (backup/'remote_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


def verify(root,manifest_path):
    expected=json.loads(manifest_path.read_text())['files'];actual=inventory(root)
    if expected!=actual:
        diff=sorted(k for k in set(actual)|set(expected) if actual.get(k)!=expected.get(k))
        raise ValueError('Workspace mismatch: '+json.dumps(diff))
    print(json.dumps(dict(status='CANONICAL_WORKSPACE_HASH_MATCH',files=len(actual)),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['export','restore','verify'])
    p.add_argument('--root',default=str(Path(__file__).resolve().parent));p.add_argument('--token')
    p.add_argument('--package');p.add_argument('--hashfile');p.add_argument('--manifest');opt=p.parse_args()
    root=Path(opt.root).resolve()
    if opt.action=='export':export(root,opt.token)
    elif opt.action=='restore':restore(root,Path(opt.package),Path(opt.hashfile),opt.token)
    else:verify(root,Path(opt.manifest))


if __name__=='__main__':main()
