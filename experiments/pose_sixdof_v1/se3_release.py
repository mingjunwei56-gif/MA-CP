import argparse
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
CONFIG_SHA='ccd0adba7b66129ab7d3b8f6a3eec206ec7e7a0d441691b067a856b101c19afd'
WEIGHT_SHA='2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2'
ARCHIVE='pose_sixdof_v1_20261208.tar.gz'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def verify():
    m=read(HERE/'manifest.json')
    for n,h in m.items():
        if sha(HERE/n)!=h:raise ValueError('Six-DOF release/dependency differs: '+n)
    return m
def check_baseline(model):
    values={str(Path(model)/'config.yaml'):CONFIG_SHA,str(Path(model)/'net_epoch26.pth'):WEIGHT_SHA}
    for p,h in values.items():
        if sha(p)!=h:raise ValueError('Frozen CoSDH baseline differs: '+p)
    return values
def source_hashes(upstream):return {p.relative_to(upstream).as_posix():sha(p) for p in (Path(upstream)/'opencood').rglob('*.py')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--pack',action='store_true');a=p.parse_args();m=verify();print('SIXDOF_RELEASE_HASH_OK files:',len(m))
    if a.pack:
        archive=HERE/ARCHIVE
        with tarfile.open(archive,'w:gz') as t:
            for n in [n for n in m if '..'not in Path(n).parts]+['manifest.json','local_validation.json']:t.add(HERE/n,arcname=HERE.name+'/'+n,recursive=False)
        print('Archive:',archive,'bytes:',archive.stat().st_size,'sha256:',sha(archive))


if __name__=='__main__':main()
