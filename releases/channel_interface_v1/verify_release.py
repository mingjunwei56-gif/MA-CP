"""Fail closed if this release or its declared baseline imports differ."""
import hashlib
import json
from pathlib import Path


def main():
    release=Path(__file__).resolve().parent;platform=release.parents[1]
    manifest=json.loads((release/'release_manifest.json').read_text(encoding='utf8'))
    for group,root in (('release_files',release),('baseline_imports',platform)):
        for name,expected in manifest[group].items():
            if Path(name).name!=name:raise ValueError('Invalid manifest path')
            actual=hashlib.sha256((root/name).read_bytes()).hexdigest()
            if actual!=expected:raise ValueError('Hash mismatch: '+str(root/name))
    print(json.dumps(dict(status='CHANNEL_INTERFACE_RELEASE_HASH_OK',
                          release_files=len(manifest['release_files']),baseline_imports=len(manifest['baseline_imports'])),indent=2))


if __name__=='__main__':main()
