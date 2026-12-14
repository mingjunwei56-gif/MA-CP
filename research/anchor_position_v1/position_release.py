"""Independent position ablation release; original modules/evidence immutable."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'anchor_summary_v1'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def verify():
    manifest=read(HERE/'manifest.json')
    for name,value in manifest.items():
        if sha(HERE/name)!=value:raise ValueError('Position release/dependency differs: '+name)
    return manifest


def verify_reference(source):
    reference=read(HERE/'reference.json')
    for name,value in reference['source_sha256'].items():
        if sha(Path(source)/name)!=value:raise ValueError('Original evidence changed: '+name)
    return reference


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pack',action='store_true');args=parser.parse_args()
    manifest=verify();print('ANCHOR_POSITION_RELEASE_HASH_OK files:',len(manifest))
    if args.pack:
        archive=HERE/'anchor_position_v1_20261207.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for name in [n for n in manifest if '..' not in Path(n).parts]+['manifest.json','local_validation.json']:
                tar.add(HERE/name,arcname=HERE.name+'/'+name,recursive=False)
        print('Archive:',archive,'bytes:',archive.stat().st_size,'sha256:',sha(archive))


if __name__=='__main__':main()
