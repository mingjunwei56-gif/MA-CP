"""Audit C2 conditional geometry/pathloss with provenance-preserving link budget."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'channel_inputs_c1'))
from pathloss import pathloss_db
from link_budget import calculate,K_B


def main():
    p=argparse.ArgumentParser();p.add_argument('--pathloss-dir',required=True,type=Path)
    p.add_argument('--assumptions-json',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    source=a.pathloss_dir/'result.json';links=a.pathloss_dir/'conditional_links.jsonl'
    prior=json.loads(source.read_text(encoding='utf8'));profile=prior['profile']
    assumptions=json.loads(a.assumptions_json.read_text(encoding='utf8'))
    if assumptions['boltzmann_j_per_k']['value']!=K_B:raise ValueError('Constant mismatch')
    if assumptions['interference']['value']!='excluded':raise ValueError('Interference not implemented')
    rows=[json.loads(x) for x in links.read_text(encoding='utf8').splitlines() if x.strip()]
    if not rows:raise ValueError('Empty input')
    results=[]
    for row in rows:
        expected=pathloss_db(row['distance_proxy_m'],profile['carrier_ghz']['value'],
            scenario=profile['scenario']['value'],condition=row['assumed_condition'])
        if not math.isclose(row['pathloss_db'],expected,abs_tol=1e-8,rel_tol=0):raise ValueError('C2 formula/profile mismatch')
        budget=calculate(pathloss_db=row['pathloss_db'],tx_power_dbm=profile['tx_power_dbm']['value'],
            tx_gain_dbi=assumptions['tx_gain_dbi']['value'],rx_gain_dbi=assumptions['rx_gain_dbi']['value'],
            additional_loss_db=assumptions['additional_loss_db']['value'],bandwidth_hz=profile['bandwidth_mhz']['value']*1e6,
            noise_figure_db=profile['receiver_noise_figure_db']['value'],reference_temperature_k=assumptions['noise_reference_temperature_k']['value'])
        results.append(dict(row,**budget))
    ranges={}
    for condition in sorted({x['assumed_condition'] for x in results}):
        chosen=[r for r in results if r['assumed_condition']==condition]
        ranges[condition]={key:dict(min=min(r[key] for r in chosen),max=max(r[key] for r in chosen))
                           for key in ('received_power_dbm','noise_limited_snr_db')}
    summary=dict(schema='conditional-link-budget-v1',links=prior['links'],cases=len(results),
        profile=profile,assumptions=assumptions,condition_ranges=ranges,
        thermal_noise_dbm=results[0]['thermal_noise_dbm'],equivalent_input_noise_dbm=results[0]['equivalent_input_noise_dbm'],
        source_result_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_links_sha256=hashlib.sha256(links.read_bytes()).hexdigest(),
        assumptions_sha256=hashlib.sha256(a.assumptions_json.read_bytes()).hexdigest(),
        deployment_calibrated=False,scope='Conditional scalar received power and noise-limited SNR. Full power across full bandwidth, no interference/fading/PHY decoding/MAC. Not measured power, SINR, BLER, packet delivery or throughput.')
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (a.output_dir/'link_budgets.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    print('links:',prior['links'],'bandwidth_MHz:',profile['bandwidth_mhz']['value'],'tx_dBm:',profile['tx_power_dbm']['value'])
    print('equivalent_input_noise_dBm:',round(summary['equivalent_input_noise_dbm'],4))
    for condition,fields in ranges.items():
        print('assumed_'+condition, '; '.join(k+'='+str([round(v['min'],4),round(v['max'],4)]) for k,v in fields.items()))
    print('deployment_calibrated: False; packet_delivery_model: not_connected')
    print('CONDITIONAL_LINK_BUDGET_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
