"""Independent observer release; the original v1 manifest is immutable."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def verify():
    manifest=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    for name,expected in manifest.items():
        if sha(HERE/name)!=expected:raise ValueError('Capture source/dependency differs: '+name)
    return manifest


def verify_reference(source):
    reference=json.loads((HERE/'reference.json').read_text(encoding='utf-8'))
    for name,expected in reference['source_sha256'].items():
        if sha(Path(source)/name)!=expected:raise ValueError('Original run evidence differs: '+name)
    return reference


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pack',action='store_true')
    args=parser.parse_args()
    manifest=verify()
    print('ANCHOR_CAPTURE_RELEASE_HASH_OK files:',len(manifest))
    if args.pack:
        archive=HERE/'anchor_capture_v1_20261207.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for name in [n for n in manifest if '..' not in Path(n).parts]+['manifest.json','local_validation.json']:
                tar.add(HERE/name,arcname=HERE.name+'/'+name,recursive=False)
        print('Archive:',archive,'bytes:',archive.stat().st_size,'sha256:',sha(archive))


if __name__=='__main__':main()
