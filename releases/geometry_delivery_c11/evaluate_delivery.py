"""Connect authentic C3 budget rows to conditional C5/C10 delivery diagnostics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'releases/tb_channel_c10'))
from audit_channel import session,decode_reference


def validate_budget(summary,rows):
    if summary.get('schema')!='conditional-link-budget-v1':raise ValueError('Expected C3 budget schema')
    if summary.get('deployment_calibrated') is not False:raise ValueError('Unexpected calibration claim')
    if not rows or len(rows)!=summary['cases']:raise ValueError('Budget case count mismatch')
    identities=set()
    for row in rows:
        identity=tuple(row[k] for k in ('frame','sender','receiver','assumed_condition'))
        if identity in identities:raise ValueError('Duplicate link/condition row')
        identities.add(identity)
        if row['assumed_condition'] not in ('LOS','NLOS'):raise ValueError('Unsupported conditional state')
        for name in ('distance_proxy_m','noise_limited_snr_db','received_power_dbm','equivalent_input_noise_dbm'):
            if not math.isfinite(row[name]):raise ValueError('Nonfinite budget value')
        if row['distance_proxy_m']<=0:raise ValueError('Nonpositive distance')
        if not math.isclose(row['noise_limited_snr_db'],row['received_power_dbm']-row['equivalent_input_noise_dbm'],abs_tol=1e-8,rel_tol=0):
            raise ValueError('Inconsistent SNR arithmetic')


def main():
    p=argparse.ArgumentParser();p.add_argument('--budget-dir',type=Path,required=True)
    p.add_argument('--resources-result',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--seed',type=int,default=303)
    o=p.parse_args()
    summary_path=o.budget_dir/'result.json';row_path=o.budget_dir/'link_budgets.jsonl'
    # Read all required evidence before creating output; no synthetic replacement.
    prior=json.loads(summary_path.read_text(encoding='utf8'))
    rows=[json.loads(s) for s in row_path.read_text(encoding='utf8').splitlines() if s.strip()]
    validate_budget(prior,rows)
    resource=json.loads(o.resources_result.read_text(encoding='utf8'))
    if resource.get('schema')!='sci2-derived-resource-tbs-v1':raise ValueError('Expected C7 TBS evidence')
    curve_path=ROOT/'releases/phy_reference_c4/curves.json'
    curves=json.loads(curve_path.read_text(encoding='utf8'))['curves'];results=[]
    for row in rows:
        for case in resource['cases']:
            identity=[row[k] for k in ('frame','sender','receiver','assumed_condition')]+[case['mcs'],o.seed]
            seed=int.from_bytes(hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).digest()[:8],'big')
            detail=decode_reference(case['tbs_bytes'],case['mcs'],row['noise_limited_snr_db'],curves)
            results.append(dict(frame=row['frame'],sender=row['sender'],receiver=row['receiver'],
                assumed_condition=row['assumed_condition'],distance_proxy_m=row['distance_proxy_m'],
                flat_sinr_proxy_db=row['noise_limited_snr_db'],mcs=case['mcs'],tbs_bytes=case['tbs_bytes'],
                reference=detail,trial=session(case['tbs_bytes'],detail['reference_tbler'],seed)))
    groups=[]
    for condition in sorted({r['assumed_condition'] for r in results}):
        for mcs in sorted({r['mcs'] for r in results}):
            chosen=[r for r in results if r['assumed_condition']==condition and r['mcs']==mcs]
            groups.append(dict(assumed_condition=condition,mcs=mcs,link_trials=len(chosen),
                verified=sum(r['trial']['verified'] for r in chosen),
                pending=sum(r['trial']['pending'] for r in chosen),
                reference_tbler_min=min(r['reference']['reference_tbler'] for r in chosen),
                reference_tbler_max=max(r['reference']['reference_tbler'] for r in chosen),
                lookup_regions=sorted({r['reference']['lookup_region'] for r in chosen}),
                padded_mac_bytes=sum(r['trial']['stats']['padded_mac_bytes'] for r in chosen)))
    summary=dict(schema='geometry-conditional-delivery-v1',budget_cases=len(rows),trial_cases=len(results),groups=groups,
        budget_profile=prior['profile'],budget_assumptions=prior['assumptions'],
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (summary_path,row_path,o.resources_result,curve_path)},
        scope='Each budget row is an independent diagnostic fixture session, not a temporal CoSDH traffic stream. C3 noise-only full-bandwidth SNR reused as flat effective SINR proxy; no per-RE power/noise allocation or EESM. Conditional LOS/NLOS, not measured states. Same proxy forward/reverse; independent TB/attempt/direction erasures. Three virtual attempts. No SCI errors/HARQ/fading/interference/MAC/slots/physical timing/sockets/AP. Original C3 geometry uses LiDAR positions, not verified antenna locations. Single trials are not reliability estimates; no PC5 calibration.')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (o.output_dir/'delivery_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    for g in groups:print(g['assumed_condition'],'MCS',g['mcs'],'verified/pending:',g['verified'],g['pending'],'TBLER:',g['reference_tbler_min'],g['reference_tbler_max'],'regions:',','.join(g['lookup_regions']))
    print('GEOMETRY_DELIVERY_REFERENCE_OK',o.output_dir/'result.json')


if __name__=='__main__':main()
