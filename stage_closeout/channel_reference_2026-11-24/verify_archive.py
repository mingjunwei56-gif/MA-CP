"""Verify downloaded evidence without extracting files."""
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--sha256-file',type=Path,required=True);o=p.parse_args()
    expected=o.sha256_file.read_text().split()[0]
    if hashlib.sha256(o.archive.read_bytes()).hexdigest()!=expected:raise ValueError('Archive SHA256 mismatch')
    with tarfile.open(o.archive,'r:gz') as tar:
        members=tar.getmembers();names=[m.name for m in members]
        if len(names)!=len(set(names)):raise ValueError('Duplicate archive members')
        for member in members:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or '\\' in member.name:raise ValueError('Unsafe member')
        manifest=json.load(tar.extractfile('_archive_manifest.json'))
        if set(names)!={f['path'] for f in manifest['files']}|{'_archive_manifest.json'}:raise ValueError('Manifest membership mismatch')
        for f in manifest['files']:
            data=tar.extractfile(f['path']).read()
            if len(data)!=f['bytes'] or hashlib.sha256(data).hexdigest()!=f['sha256']:raise ValueError(('File mismatch',f['path']))
    print('DOWNLOADED_STAGE_ARCHIVE_VERIFIED files:',len(manifest['files']))
    print('scope: archive contents verified; active local/remote workspaces not asserted identical')

if __name__=='__main__':main()
