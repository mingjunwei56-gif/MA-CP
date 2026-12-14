"""Apply frozen C14 allocation to recorded C3 links without altering originals."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'releases/channel_budget_c3',ROOT/'releases/resource_power_c14',ROOT/'releases/geometry_delivery_c11'):
    sys.path.insert(0,str(path))
from link_budget import calculate
from build_profile import derive
from evaluate_delivery import validate_budget

def close(a,b):
    if not math.isclose(a,b,abs_tol=1e-8,rel_tol=0):raise ValueError('Profile/budget numeric mismatch')

def prepare(prior,frozen):
    if frozen['schema']!='conditional-simulator-grid-power-v1' or frozen['policy']!='UNIFORM_POWER_ALLOCATION_BW':
        raise ValueError('Expected frozen C14 full-grid policy')
    inputs=frozen['inputs'];derived=derive(**inputs)
    for key,value in derived.items():close(value,frozen['derived'][key])
    radio=prior['profile'];assumptions=prior['assumptions']
    if radio!=frozen['inherited_radio_profile']:raise ValueError('Radio provenance differs')
    for actual,expected in ((radio['bandwidth_mhz']['value']*1e6,inputs['nominal_hz']),
        (radio['tx_power_dbm']['value'],inputs['total_dbm']),
        (radio['receiver_noise_figure_db']['value'],inputs['nf_db']),
        (assumptions['noise_reference_temperature_k']['value'],inputs['temperature'])):close(actual,expected)
    if assumptions['interference']['value']!='excluded' or assumptions['power_allocation']['value']!='full_tx_power_over_full_bandwidth':
        raise ValueError('Unexpected original budget assumptions')
    return inputs,derived

def convert(row,prior,frozen):
    inputs,d=prepare(prior,frozen);a=prior['assumptions']
    common=dict(pathloss_db=row['pathloss_db'],tx_gain_dbi=a['tx_gain_dbi']['value'],
        rx_gain_dbi=a['rx_gain_dbi']['value'],additional_loss_db=a['additional_loss_db']['value'],
        noise_figure_db=inputs['nf_db'],reference_temperature_k=inputs['temperature'])
    old=calculate(**common,tx_power_dbm=inputs['total_dbm'],bandwidth_hz=inputs['nominal_hz'])
    for key,value in old.items():close(value,row[key])
    new=calculate(**common,tx_power_dbm=d['allocated_tx_dbm'],bandwidth_hz=d['allocated_bandwidth_hz'])
    delta=new['noise_limited_snr_db']-old['noise_limited_snr_db']
    close(delta,d['grid_vs_nominal_snr_change_db'])
    return dict(row,**new,original_fullband_budget=old,allocated_tx_dbm=d['allocated_tx_dbm'],
        allocated_bandwidth_hz=d['allocated_bandwidth_hz'],snr_change_vs_original_db=delta)

def main():
    p=argparse.ArgumentParser();p.add_argument('--budget-dir',type=Path,required=True)
    p.add_argument('--frozen-profile',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    o=p.parse_args();summary_path=o.budget_dir/'result.json';rows_path=o.budget_dir/'link_budgets.jsonl'
    prior=json.loads(summary_path.read_text(encoding='utf8'));frozen=json.loads(o.frozen_profile.read_text(encoding='utf8'))
    rows=[json.loads(s) for s in rows_path.read_text(encoding='utf8').splitlines() if s.strip()]
    validate_budget(prior,rows);prepare(prior,frozen)
    results=[convert(row,prior,frozen) for row in rows];groups=[]
    for condition in sorted({r['assumed_condition'] for r in results}):
        chosen=[r for r in results if r['assumed_condition']==condition]
        groups.append(dict(assumed_condition=condition,cases=len(chosen),
            snr_min_db=min(r['noise_limited_snr_db'] for r in chosen),snr_max_db=max(r['noise_limited_snr_db'] for r in chosen),
            delta_min_db=min(r['snr_change_vs_original_db'] for r in chosen),delta_max_db=max(r['snr_change_vs_original_db'] for r in chosen)))
    summary=dict(schema='conditional-allocated-link-budget-v1',cases=len(results),groups=groups,
        frozen_profile=frozen,original_profile=prior['profile'],original_assumptions=prior['assumptions'],
        deployment_calibrated=False,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (summary_path,rows_path,o.frozen_profile)},
        scope='C3 geometry/pathloss unchanged. C14 simulator-specific grid and full-grid PSD applied to actual10RB signal and kTB noise bandwidth. Each original budget recomputed and checked. New schema intentionally differs from old fullband budget. No delivery/AP, interference/fading/SCI errors/EESM or hardware compliance claim. Original result retained.')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (o.output_dir/'link_budgets.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    print('allocated_tx_dBm:',round(results[0]['allocated_tx_dbm'],6),'noise_dBm:',round(results[0]['equivalent_input_noise_dbm'],6))
    for g in groups:print(g['assumed_condition'],'SNR_dB:',round(g['snr_min_db'],6),round(g['snr_max_db'],6),'change_dB:',round(g['delta_min_db'],6),round(g['delta_max_db'],6))
    print('ALLOCATED_LINK_BUDGET_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
