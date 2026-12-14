"""Read-only coverage audit of C11 trials against their pinned C4 curve."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'releases/phy_tb_c5'))
from tb_reference import decode_reference


def coverage(value,lower,upper):
    if not all(math.isfinite(v) for v in (value,lower,upper)) or lower>upper:
        raise ValueError('Invalid coverage bounds/value')
    region='below_reference_grid' if value<lower else 'above_reference_grid' if value>upper else 'sample_floor'
    return dict(region=region,db_above_lower=value-lower,db_above_upper=value-upper,
                outside_distance_db=max(lower-value,value-upper,0.))


def audit(rows,curves):
    if not rows:raise ValueError('Empty trials')
    output=[]
    for row in rows:
        ref=decode_reference(row['tbs_bytes'],row['mcs'],row['flat_sinr_proxy_db'],curves)
        if ref!=row['reference']:raise ValueError('Trial/reference mismatch; stop rather than reinterpret')
        curve=next(c for c in curves if (c['bg'],c['mcs'],c['cb_size_bits'])==(ref['lookup_bg'],row['mcs'],ref['curve_cb_bits']))
        lower,upper=curve['sinr_db'][0],curve['sinr_db'][-1]
        c=coverage(row['flat_sinr_proxy_db'],lower,upper)
        if c['region']!=ref['lookup_region']:raise ValueError('Region mismatch')
        output.append(dict(frame=row['frame'],sender=row['sender'],receiver=row['receiver'],
            assumed_condition=row['assumed_condition'],mcs=row['mcs'],tbs_bytes=row['tbs_bytes'],
            lookup_bg=ref['lookup_bg'],segmented_cb_bits=ref['cb_bits'],curve_cb_bits=ref['curve_cb_bits'],
            cb_size_difference_bits=ref['cb_bits']-ref['curve_cb_bits'],
            input_proxy_db=row['flat_sinr_proxy_db'],curve_lower_db=lower,curve_upper_db=upper,
            reference_tbler=ref['reference_tbler'],**c))
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--delivery-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    summary_path=o.delivery_dir/'result.json';trials_path=o.delivery_dir/'delivery_trials.jsonl'
    prior=json.loads(summary_path.read_text(encoding='utf8'))
    if prior['schema']!='geometry-conditional-delivery-v1':raise ValueError('Expected C11 result')
    curve_path=ROOT/'releases/phy_reference_c4/curves.json';digest=hashlib.sha256(curve_path.read_bytes()).hexdigest()
    if digest not in prior['input_sha256'].values():raise ValueError('Curve source hash differs from C11')
    rows=[json.loads(s) for s in trials_path.read_text(encoding='utf8').splitlines() if s.strip()]
    if len(rows)!=prior['trial_cases']:raise ValueError('Trial count mismatch')
    results=audit(rows,json.loads(curve_path.read_text(encoding='utf8'))['curves']);groups=[]
    identities=sorted({(r['assumed_condition'],r['mcs'],r['tbs_bytes'],r['lookup_bg'],r['curve_cb_bits']) for r in results})
    for identity in identities:
        chosen=[r for r in results if (r['assumed_condition'],r['mcs'],r['tbs_bytes'],r['lookup_bg'],r['curve_cb_bits'])==identity]
        g=dict(assumed_condition=identity[0],mcs=identity[1],tbs_bytes=identity[2],lookup_bg=identity[3],curve_cb_bits=identity[4],
            trials=len(chosen),curve_lower_db=chosen[0]['curve_lower_db'],curve_upper_db=chosen[0]['curve_upper_db'],
            input_min_db=min(r['input_proxy_db'] for r in chosen),input_max_db=max(r['input_proxy_db'] for r in chosen),
            outside_min_db=min(r['outside_distance_db'] for r in chosen),outside_max_db=max(r['outside_distance_db'] for r in chosen),
            regions={region:sum(r['region']==region for r in chosen) for region in ('below_reference_grid','sample_floor','above_reference_grid')})
        groups.append(g)
    summary=dict(schema='reference-curve-coverage-v1',trial_cases=len(results),groups=groups,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (summary_path,trials_path,curve_path)},
        scope='Read-only C11 diagnostic. Outside-grid 0/1 are reference lookup conventions, not extrapolated physical guarantees. Signed boundary distances and CB-size quantization recorded. No parameters changed, new channel trials, model/AP or deployment calibration.')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (o.output_dir/'coverage.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    for g in groups:
        print(f"{g['assumed_condition']} MCS{g['mcs']} BG{g['lookup_bg']} CB{g['curve_cb_bits']}: input=[{g['input_min_db']:.4f},{g['input_max_db']:.4f}] curve=[{g['curve_lower_db']:.4f},{g['curve_upper_db']:.4f}] outside_dB=[{g['outside_min_db']:.4f},{g['outside_max_db']:.4f}] counts={g['regions']}")
    print('CURVE_COVERAGE_OK',o.output_dir/'result.json')


if __name__=='__main__':main()
