import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def verify():
    manifest = json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    for name, value in manifest.items():
        if sha(HERE/name) != value: raise ValueError('Shape analysis source differs: '+name)
    return manifest


if __name__ == '__main__': print('SHAPE_ANALYSIS_RELEASE_HASH_OK files:', len(verify()))
