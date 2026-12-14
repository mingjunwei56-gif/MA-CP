"""Read-only release, checkpoint and original-source verification helpers."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
CONFIG_SHA = 'ccd0adba7b66129ab7d3b8f6a3eec206ec7e7a0d441691b067a856b101c19afd'
WEIGHT_SHA = '2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def verify():
    manifest = read(HERE/'manifest.json')
    for name, expected in manifest.items():
        if sha(HERE/name) != expected:
            raise ValueError('Release/dependency differs: '+name)
    return manifest


def check_baseline(model):
    files = {Path(model)/'config.yaml': CONFIG_SHA, Path(model)/'net_epoch26.pth': WEIGHT_SHA}
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError('Original baseline differs: '+str(path))
    return {str(path): value for path, value in files.items()}


def source_hashes(upstream):
    return {p.relative_to(upstream).as_posix(): sha(p) for p in (Path(upstream)/'opencood').rglob('*.py')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pack', action='store_true')
    args = parser.parse_args()
    manifest = verify()
    print('JOINT_SPATIOTEMPORAL_RELEASE_HASH_OK files:', len(manifest))
    if args.pack:
        archive = HERE/'joint_spatiotemporal_v1_20261206.tar.gz'
        with tarfile.open(archive, 'w:gz') as stream:
            for name in [name for name in manifest if '..' not in Path(name).parts]+['manifest.json', 'local_validation.json']:
                stream.add(HERE/name, arcname=HERE.name+'/'+name, recursive=False)
        print('Archive:', archive, 'bytes:', archive.stat().st_size, 'sha256:', sha(archive))


if __name__ == '__main__':
    main()
