"""Standard-library release verification and upload archive creation."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', action='store_true')
    args = parser.parse_args()
    manifest = verify()
    print('SUMMARY_SPATIAL_RELEASE_HASH_OK files:', len(manifest))
    if args.pack:
        archive = HERE/'summary_spatial_error_v1_20261205.tar.gz'
        with tarfile.open(archive, 'w:gz') as stream:
            for name in [name for name in manifest if '..' not in Path(name).parts]+['manifest.json', 'local_validation.json']:
                stream.add(HERE/name, arcname=HERE.name+'/'+name, recursive=False)
        print('Archive:', archive, 'sha256:', sha(archive), 'bytes:', archive.stat().st_size)


if __name__ == '__main__':
    main()
