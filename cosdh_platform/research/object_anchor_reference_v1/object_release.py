import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
ARCHIVE_NAME='object_anchor_reference_v1_20261208_dtypefix.tar.gz'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def verify():
    m=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    for name,value in m.items():
        if sha(HERE/name)!=value:raise ValueError('Object reference source/dependency differs: '+name)
    return m


def main():
    p=argparse.ArgumentParser();p.add_argument('--pack',action='store_true');args=p.parse_args();m=verify()
    print('OBJECT_ANCHOR_RELEASE_HASH_OK files:',len(m))
    if args.pack:
        archive=HERE/ARCHIVE_NAME
        with tarfile.open(archive,'w:gz') as t:
            for name in [n for n in m if '..'not in Path(n).parts]+['manifest.json','local_validation.json']:
                t.add(HERE/name,arcname=HERE.name+'/'+name,recursive=False)
        print('Archive:',archive,'bytes:',archive.stat().st_size,'sha256:',sha(archive))


if __name__=='__main__':main()
