"""Paired replay of C11 fixture trials with validated C15 allocated budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'releases/tb_channel_c10',ROOT/'releases/allocated_budget_c15'):
    sys.path.insert(0,str(path))
from audit_channel import session,decode_reference
from evaluate_allocated import convert

def identity(row):return tuple(row[k] for k in ('frame','sender','receiver','assumed_condition'))

def compare_one(old,row,curves):
    if identity(old)!=identity(row):raise ValueError('Different links')
    if abs(old['flat_sinr_proxy_db']-row['original_fullband_budget']['noise_limited_snr_db'])>1e-8:raise ValueError('Baseline SNR differs')
    detail=decode_reference(old['tbs_bytes'],old['mcs'],row['original_fullband_budget']['noise_limited_snr_db'],curves)
    if detail!=old['reference']:raise ValueError('Original reference differs')
    seed=old['trial']['seed']
    if session(old['tbs_bytes'],detail['reference_tbler'],seed)!=old['trial']:
        raise ValueError('Original trial not reproducible; stop comparison')
    new_detail=decode_reference(old['tbs_bytes'],old['mcs'],row['noise_limited_snr_db'],curves)
    new_trial=session(old['tbs_bytes'],new_detail['reference_tbler'],seed)
    return dict(frame=old['frame'],sender=old['sender'],receiver=old['receiver'],assumed_condition=old['assumed_condition'],
        mcs=old['mcs'],tbs_bytes=old['tbs_bytes'],flat_sinr_proxy_db=row['noise_limited_snr_db'],
        reference=new_detail,trial=new_trial,original_proxy_db=old['flat_sinr_proxy_db'],
        snr_change_db=row['noise_limited_snr_db']-old['flat_sinr_proxy_db'],
        tbler_changed=new_detail['reference_tbler']!=detail['reference_tbler'],
        delivery_changed=new_trial['verified']!=old['trial']['verified'],
        trial_changed=new_trial!=old['trial'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--budget-dir',type=Path,required=True)
    p.add_argument('--baseline-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    o=p.parse_args();bs=o.budget_dir/'result.json';br=o.budget_dir/'link_budgets.jsonl'
    os=o.baseline_dir/'result.json';ot=o.baseline_dir/'delivery_trials.jsonl'
    budget=json.loads(bs.read_text(encoding='utf8'));baseline=json.loads(os.read_text(encoding='utf8'))
    if budget['schema']!='conditional-allocated-link-budget-v1' or baseline['schema']!='geometry-conditional-delivery-v1':raise ValueError('Wrong input schemas')
    frozen=budget['frozen_profile'];curve_path=ROOT/'releases/phy_reference_c4/curves.json'
    if hashlib.sha256(curve_path.read_bytes()).hexdigest() not in baseline['input_sha256'].values():raise ValueError('Baseline curve hash mismatch')
    if not set(frozen['input_sha256'].values()).intersection(baseline['input_sha256'].values()):raise ValueError('No shared resource evidence hash')
    rows=[json.loads(s) for s in br.read_text(encoding='utf8').splitlines() if s.strip()]
    old=[json.loads(s) for s in ot.read_text(encoding='utf8').splitlines() if s.strip()]
    if len(rows)!=budget['cases'] or len(old)!=baseline['trial_cases']:raise ValueError('Count mismatch')
    mapping={identity(r):r for r in rows}
    if len(mapping)!=len(rows) or {identity(r) for r in old}!=set(mapping):raise ValueError('Link sets differ/duplicate')
    prior=dict(profile=budget['original_profile'],assumptions=budget['original_assumptions'])
    for row in rows:
        original=dict(row,**row['original_fullband_budget']);expected=convert(original,prior,frozen)
        for key in ('noise_limited_snr_db','received_power_dbm','equivalent_input_noise_dbm','allocated_tx_dbm','allocated_bandwidth_hz'):
            if abs(expected[key]-row[key])>1e-8:raise ValueError('Allocated budget mismatch')
    cases={c['mcs']:c['tbs_bytes'] for c in frozen['inherited_tbs_cases']}
    trial_keys=[identity(r)+(r['mcs'],) for r in old]
    if len(set(trial_keys))!=len(old):raise ValueError('Duplicate baseline trial')
    if any(cases.get(r['mcs'])!=r['tbs_bytes'] for r in old):raise ValueError('TBS/resource mismatch')
    curves=json.loads(curve_path.read_text(encoding='utf8'))['curves']
    results=[compare_one(r,mapping[identity(r)],curves) for r in old];groups=[]
    for condition,mcs in sorted({(r['assumed_condition'],r['mcs']) for r in results}):
        chosen=[r for r in results if (r['assumed_condition'],r['mcs'])==(condition,mcs)]
        groups.append(dict(assumed_condition=condition,mcs=mcs,trials=len(chosen),
            verified=sum(r['trial']['verified'] for r in chosen),pending=sum(r['trial']['pending'] for r in chosen),
            tbler_changed=sum(r['tbler_changed'] for r in chosen),delivery_changed=sum(r['delivery_changed'] for r in chosen),
            trial_changed=sum(r['trial_changed'] for r in chosen)))
    summary=dict(schema='allocated-delivery-comparison-v1',trial_cases=len(results),groups=groups,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (bs,br,os,ot,curve_path)},
        scope='Paired independent fixture sessions; original C11 seeds, TBS, three-attempt policy and code reused. Only validated allocated-budget SNR changes. Flat noise-only proxy; independent erasures, no HARQ/SCI failure/fading/interference/MAC/timing/sockets/AP or PC5 calibration. Baseline trials recomputed exactly. No source result overwritten.')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (o.output_dir/'delivery_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    for g in groups:print(g['assumed_condition'],'MCS',g['mcs'],'verified/pending:',g['verified'],g['pending'],'TBLER_changed:',g['tbler_changed'],'delivery_changed:',g['delivery_changed'],'trial_changed:',g['trial_changed'])
    print('ALLOCATED_DELIVERY_COMPARISON_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
