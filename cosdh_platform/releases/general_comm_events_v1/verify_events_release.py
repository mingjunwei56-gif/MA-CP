import hashlib
import json
from pathlib import Path


def main():
    here=Path(__file__).resolve().parent;platform=here.parents[1]
    manifest=json.loads((here/'release_manifest.json').read_text(encoding='utf8'))
    for name,expected in manifest['files'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe manifest')
        target=platform/relative
        if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('Source mismatch: '+name)
    print(json.dumps(dict(status='GENERAL_EVENTS_RELEASE_HASH_OK',checked_files=len(manifest['files'])),indent=2))


if __name__=='__main__':main()
