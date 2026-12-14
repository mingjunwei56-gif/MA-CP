import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def verify():
    manifest=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    for name,value in manifest.items():
        if sha(HERE/name)!=value:raise ValueError('Reliability data source/dependency differs: '+name)
    return manifest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pack',action='store_true');args=parser.parse_args()
    manifest=verify();print('RELIABILITY_DATA_RELEASE_HASH_OK files:',len(manifest))
    if args.pack:
        path=HERE/'anchor_reliability_data_v1_20261207.tar.gz'
        with tarfile.open(path,'w:gz') as tar:
            for name in [n for n in manifest if '..' not in Path(n).parts]+['manifest.json','local_validation.json']:
                tar.add(HERE/name,arcname=HERE.name+'/'+name,recursive=False)
        print('Archive:',path,'bytes:',path.stat().st_size,'sha256:',sha(path))


if __name__=='__main__':main()
