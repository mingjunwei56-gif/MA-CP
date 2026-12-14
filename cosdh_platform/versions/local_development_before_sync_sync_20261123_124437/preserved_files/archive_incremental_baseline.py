"""Create a non-overwriting local source snapshot with per-file SHA256."""
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    root=Path(__file__).resolve().parent
    out=root/'baseline_archives'/'incremental_baseline_2026-11-23'
    if out.exists():raise FileExistsError(out)
    sources=sorted(p for p in root.iterdir() if p.is_file() and p.suffix in ('.py','.txt','.json'))
    records=[dict(path=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources]
    out.mkdir(parents=True)
    metadata=dict(tag=out.name,scope='Local platform root source/config/document snapshot, not remote source verification or environment freeze',
                  excludes=['datasets','checkpoints','remote run outputs','large evidence archives','npy feature snapshots'],files=records)
    manifest=out/'source_manifest.json';manifest.write_text(json.dumps(metadata,indent=2),encoding='utf8')
    archive=out/'platform_source.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sources:z.write(p,'cosdh_platform/'+p.name)
        z.write(manifest,'source_manifest.json')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise AssertionError('ZIP CRC failure')
        for r in records:
            if hashlib.sha256(z.read('cosdh_platform/'+r['path'])).hexdigest()!=r['sha256']:
                raise AssertionError('Archive hash mismatch')
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    (out/'archive_sha256.txt').write_text(digest+'  platform_source.zip\n',encoding='ascii')
    print(json.dumps(dict(status='LOCAL_BASELINE_ARCHIVED',files=len(records),archive=str(archive),sha256=digest),indent=2))


if __name__=='__main__':main()
