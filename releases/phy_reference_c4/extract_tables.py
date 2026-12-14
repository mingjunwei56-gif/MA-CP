"""Rebuild table data from the retained CTTC documentation snapshot, offline.
Extracted CTTC table data is GPL-2.0-only; preserve original attribution.
"""
import hashlib
import json
from pathlib import Path
import re


def main():
    here=Path(__file__).resolve().parent;source=here/'reference/nr-eesm-t1.cc'
    text=source.read_text(encoding='utf8');curves=[]
    pattern=r'\{(\d+)U,\s*// SINR and BLER for CBS.*?DoubleTuple\s*\{\s*\{([^{}]+)\}[^{}]*\{([^{}]+)\}'
    for match in re.finditer(pattern,text,re.S):
        prefix=text[:match.start()]
        bg=int(re.findall(r'BG TYPE\s+(\d+)',prefix)[-1]);mcs=int(re.findall(r'//\s*MCS\s+(\d+)',prefix)[-1])
        def numbers(body):return [float(x.strip()) for x in re.sub(r'//[^\n]*','',body).split(',') if x.strip()]
        x,y=numbers(match[2]),numbers(match[3])
        if len(x)!=len(y) or any(not 0<=v<=1 for v in y) or any(b<=a for a,b in zip(x,x[1:])):
            raise ValueError('Malformed curve')
        curves.append(dict(bg=bg,mcs=mcs,cb_size_bits=int(match[1]),sinr_db=x,cbler=y))
    if len(curves)!=1332:raise ValueError('Snapshot table count changed')
    result=dict(source_release='nr-v5.2-1-g7ae5da15 (documentation snapshot)',
        license='GPL-2.0-only; original CTTC attribution retained in reference snapshots',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),curves=curves)
    (here/'curves.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('EXTRACTED_REFERENCE_CURVES',len(curves))


if __name__=='__main__':main()
