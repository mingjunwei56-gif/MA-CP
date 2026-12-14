import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def verify():
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    for name, value in manifest.items():
        if sha(HERE / name) != value: raise ValueError('Analysis source/parent release differs: ' + name)
    return manifest


def main():
    p = argparse.ArgumentParser(); p.add_argument('--pack', action='store_true'); args = p.parse_args()
    manifest = verify(); print('RELIABILITY_ANALYSIS_RELEASE_HASH_OK files:', len(manifest))
    if args.pack:
        archive = HERE / 'reliability_analysis_v1_20261207.tar.gz'
        with tarfile.open(archive, 'w:gz') as t:
            for name in [n for n in manifest if '..' not in Path(n).parts] + ['manifest.json', 'local_validation.json']:
                t.add(HERE / name, arcname='analysis_v1/' + name, recursive=False)
        print('Archive:', archive, 'bytes:', archive.stat().st_size, 'sha256:', sha(archive))


if __name__ == '__main__': main()
