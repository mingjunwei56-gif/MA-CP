"""Conditional NR LDPC code-block lookup; not packet/TB error model.
Curve data: CTTC 5G-LENA, GPL-2.0-only, attribution in reference snapshots.
"""
import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path


def lookup(curve,sinr_db):
    if not math.isfinite(sinr_db):raise ValueError('Finite SINR dB required')
    x=curve['sinr_db'];y=curve['cbler']
    # Match reference MappingSinrBler: below first=>1, above last=>0,
    # otherwise select greatest sampled SINR <= query; no interpolation.
    if sinr_db<x[0]:return 1.,'below_reference_grid'
    if sinr_db>x[-1]:return 0.,'above_reference_grid'
    return y[bisect_right(x,sinr_db)-1],'sample_floor'


def main():
    p=argparse.ArgumentParser();p.add_argument('--budget-dir',type=Path,required=True)
    p.add_argument('--mcs',type=int,nargs='+',required=True);p.add_argument('--bg',type=int,required=True)
    p.add_argument('--cb-size-bits',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    here=Path(__file__).resolve().parent;tables=json.loads((here/'curves.json').read_text(encoding='utf8'))
    selected={}
    for mcs in a.mcs:
        found=[c for c in tables['curves'] if (c['bg'],c['mcs'],c['cb_size_bits'])==(a.bg,mcs,a.cb_size_bits)]
        if len(found)!=1:raise ValueError('Require an exact recorded BG/MCS/CB size; no implicit quantization')
        selected[mcs]=found[0]
    source=a.budget_dir/'link_budgets.jsonl'
    rows=[json.loads(s) for s in source.read_text(encoding='utf8').splitlines() if s.strip()]
    if not rows:raise ValueError('Empty input')
    output=[]
    for row in rows:
        for mcs,curve in selected.items():
            cbler,region=lookup(curve,row['noise_limited_snr_db'])
            output.append(dict(frame=row['frame'],sender=row['sender'],receiver=row['receiver'],
                assumed_condition=row['assumed_condition'],mcs=mcs,bg=a.bg,cb_size_bits=a.cb_size_bits,
                assumed_flat_sinr_db=row['noise_limited_snr_db'],reference_cbler=cbler,lookup_region=region))
    ranges=[]
    for mcs in selected:
        for condition in sorted({r['assumed_condition'] for r in rows}):
            values=[r for r in output if r['mcs']==mcs and r['assumed_condition']==condition]
            ranges.append(dict(mcs=mcs,condition=condition,cbler_min=min(v['reference_cbler'] for v in values),
                cbler_max=max(v['reference_cbler'] for v in values),lookup_regions=sorted({v['lookup_region'] for v in values})))
    summary=dict(schema='conditional-nr-codeblock-reference-v1',source_release=tables['source_release'],
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),curves_sha256=hashlib.sha256((here/'curves.json').read_bytes()).hexdigest(),
        bg=a.bg,cb_size_bits=a.cb_size_bits,mcs_cases=a.mcs,ranges=ranges,
        scope='Generic NR LDPC code-block reference only, not validated PC5 PHY or UDP delivery. Flat noise-limited SNR substituted as effective SINR. BG/CB/MCS are explicit reference cases, not a device profile. No TB segmentation, resource allocation, sidelink control errors, HARQ or packet mapping. Table zero/one endpoints are model conventions, not physical guarantees.')
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (a.output_dir/'codeblock_reference.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in output),encoding='utf8')
    print('reference_BG/CB_bits:',a.bg,a.cb_size_bits)
    for r in ranges:print('MCS',r['mcs'],r['condition'],'reference_CBLER:',r['cbler_min'],r['cbler_max'],'regions:',','.join(r['lookup_regions']))
    print('packet_delivery_model: not_connected; PC5_validated: False')
    print('CODEBLOCK_REFERENCE_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
