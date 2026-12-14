"""Archive existing remote stage evidence and code, never run experiments."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

REQUIRED=['runs/channel17_message_capture/result.json','runs/channel17_message_capture/message_manifest.jsonl',
 'runs/channel20_model_features/pilot_result.json','runs/channel21_complete_channel/pilot_result.json',
 'runs/channel23_model_slots/pilot_result.json','runs/channel24_first_frame/result.json',
 'runs/channel25_confidence_lossless/result.json','runs/channel26_factor_review/result.json',
 'runs/channel26_factor_review/factor_review.txt']

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True)
    o=p.parse_args();root=Path(__file__).resolve().parents[2]
    for name in REQUIRED:
        if not (root/name).is_file():raise FileNotFoundError(root/name)
    review=json.loads((root/'runs/channel26_factor_review/result.json').read_text(encoding='utf8'))
    if review.get('fixed_evidence_checked') is not True:raise ValueError('Fixed evidence review not accepted')
    capture=json.loads((root/'runs/channel17_message_capture/result.json').read_text())
    mf=root/'runs/channel17_message_capture/message_manifest.jsonl'
    if hashlib.sha256(mf.read_bytes()).hexdigest()!=capture['message_manifest_sha256']:raise ValueError('Capture manifest changed')
    rows=[json.loads(s) for s in mf.read_text().splitlines() if s.strip()]
    if len(rows)!=capture['messages']:raise ValueError('Capture count mismatch')
    for row in rows:
        file=(mf.parent/row['path']).resolve()
        if not file.is_relative_to(mf.parent.resolve()):raise ValueError('Capture path escape')
        data=file.read_bytes()
        if len(data)!=row['application_bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Captured bytes changed')
    selected=set()
    for folder in (root/'releases',root/'evidence/general_comm_joint_eval',Path(__file__).resolve().parent):
        if folder.exists():
            for f in folder.rglob('*'):
                if f.is_file() and '__pycache__' not in f.parts and f.suffix not in ('.zip','.gz','.pyc'):selected.add(f)
    for folder in (root/'runs').glob('channel[0-9]*'):
        for f in folder.rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts: selected.add(f)
    for f in root.iterdir():
        if f.is_file() and f.suffix in ('.py','.json','.txt'):selected.add(f)
    # Include the exact accepted clean evidence that seeded subsequent runs.
    clean=root/'runs/events11_recovery_acceptance/clean'
    if clean.exists():selected.update(f for f in clean.rglob('*') if f.is_file())
    for f in selected:
        if f.is_symlink() or not f.resolve().is_relative_to(root):raise ValueError('Unsafe archive input')
    o.output_dir.mkdir(parents=True,exist_ok=False);archive=o.output_dir/'channel_reference_evidence_2026-11-24.tar.gz'
    manifest=[]
    with tarfile.open(archive,'w:gz') as tar:
        for f in sorted(selected):
            relative=f.relative_to(root).as_posix();data=f.read_bytes()
            manifest.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            info=tarfile.TarInfo(relative);info.size=len(data);tar.addfile(info,io.BytesIO(data))
        payload=json.dumps(dict(schema='channel-stage-evidence-archive-v1',files=manifest,
            scope='Snapshot of existing remote evidence/code; no experiments run. Capture hashes checked; recorded baseline review accepted, not independently rerun. Excludes datasets/checkpoints/environments; not a complete executable system backup.'),indent=2).encode()
        info=tarfile.TarInfo('_archive_manifest.json');info.size=len(payload);tar.addfile(info,io.BytesIO(payload))
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    (o.output_dir/'archive_sha256.txt').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
    print('REMOTE_STAGE_ARCHIVE_OK files:',len(manifest),'bytes:',archive.stat().st_size)
    print('archive:',archive);print('sha256:',digest)

if __name__=='__main__':main()
