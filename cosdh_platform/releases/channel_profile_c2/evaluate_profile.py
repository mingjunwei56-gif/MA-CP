"""Conditional pathloss audit; never turns pathloss into packet outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'channel_inputs_c1'))
from pathloss import pathloss_db


def evaluate(rows,profile):
    if profile['antenna_position']['value']!='co_located_with_lidar':raise ValueError('Unsupported geometry assumption')
    output=[]
    for row in rows:
        for condition in profile['condition_cases']:
            output.append(dict(frame=row['frame'],scene=row['scene'],sender=row['sender'],receiver=row['receiver'],
                timestamp_key=row['timestamp_key'],distance_proxy_m=row['lidar_origin_distance_m'],
                original_channel_condition=row['channel_condition'],assumed_condition=condition,
                pathloss_db=pathloss_db(row['lidar_origin_distance_m'],profile['carrier_ghz']['value'],
                    scenario=profile['scenario']['value'],condition=condition)))
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--links-jsonl',required=True,type=Path)
    p.add_argument('--profile-json',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    profile=json.loads(a.profile_json.read_text(encoding='utf8'))
    rows=[json.loads(s) for s in a.links_jsonl.read_text(encoding='utf8').splitlines() if s.strip()]
    if not rows:raise ValueError('Empty geometry')
    results=evaluate(rows,profile)
    ranges={c:dict(min_db=min(r['pathloss_db'] for r in results if r['assumed_condition']==c),
                   max_db=max(r['pathloss_db'] for r in results if r['assumed_condition']==c)) for c in profile['condition_cases']}
    summary=dict(schema='conditional-pathloss-audit-v1',links=len(rows),carrier_ghz=profile['carrier_ghz']['value'],
        scenario=profile['scenario']['value'],pathloss_ranges=ranges,deployment_calibrated=False,
        profile=profile,input_sha256=hashlib.sha256(a.links_jsonl.read_bytes()).hexdigest(),
        profile_sha256=hashlib.sha256(a.profile_json.read_bytes()).hexdigest(),
        scope='Conditional formula values, assuming antenna co-located with LiDAR. Original channel states unchanged. No receiver-power/SNR/PER/throughput prediction; profile radio fields beyond carrier are provenance only.')
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (a.output_dir/'conditional_links.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    print('links:',len(rows),'carrier_GHz:',summary['carrier_ghz'],'scenario:',summary['scenario'])
    for c,v in ranges.items():print('assumed_'+c+'_pathloss_dB:',round(v['min_db'],4),round(v['max_db'],4))
    print('measured_channel_state: unknown; deployment_calibrated: False')
    print('CONDITIONAL_PATHLOSS_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
