"""Verify new carrier, immutable parent release and synchronized imports."""
import hashlib
import json
from pathlib import Path


def main():
    release=Path(__file__).resolve().parent;platform=release.parents[1]
    parent=release.parent/'channel_interface_v1'
    manifest=json.loads((release/'release_manifest.json').read_text(encoding='utf8'))
    for group,root in (('release_files',release),('parent_release_files',parent),('baseline_imports',platform)):
        for name,expected in manifest[group].items():
            if Path(name).name!=name:raise ValueError('Invalid manifest path')
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise ValueError('Hash mismatch: '+str(root/name))
    print(json.dumps(dict(status='COMPLETE_UDP_RELEASE_HASH_OK',
        release_files=len(manifest['release_files']),parent_release_files=len(manifest['parent_release_files']),
        baseline_imports=len(manifest['baseline_imports'])),indent=2))


if __name__=='__main__':main()
