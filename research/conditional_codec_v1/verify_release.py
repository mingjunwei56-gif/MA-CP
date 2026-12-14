import hashlib,json
from pathlib import Path


def verify():
    here=Path(__file__).resolve().parent
    manifest=json.loads((here/'release_manifest.json').read_text(encoding='utf8'))
    for name,h in manifest.items():
        if hashlib.sha256((here/name).read_bytes()).hexdigest()!=h:raise ValueError('Release hash differs: '+name)
    return len(manifest)


if __name__=='__main__':print('PHASE1_RELEASE_HASH_OK',verify())
