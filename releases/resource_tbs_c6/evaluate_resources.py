import argparse
import hashlib
import json
from pathlib import Path
from tbs import resource_tbs


def main():
    p=argparse.ArgumentParser();p.add_argument('--resource-json',type=Path,required=True)
    p.add_argument('--mcs',nargs='+',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    profile=json.loads(a.resource_json.read_text(encoding='utf8'))
    results=[dict(mcs=m,**resource_tbs(**profile['inputs'],mcs=m)) for m in a.mcs]
    summary=dict(schema='conditional-resource-tbs-v1',profile=profile,cases=results,
        profile_sha256=hashlib.sha256(a.resource_json.read_bytes()).hexdigest(),
        scope='Conditional standard TBS arithmetic only. Example resource grant and SCI2 size supplied, not derived by MAC/SCI encoder. No slot schedule/rate,UDP-to-RLC/MAC mapping,PHY error or AP connection.')
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    for r in results:print('MCS:',r['mcs'],'data_RE:',r['data_re'],'TBS_bits/bytes:',r['tbs_bits'],r['tbs_bytes'])
    print('SCI2/resource_grant: assumed; packet_delivery_model: not_connected')
    print('CONDITIONAL_RESOURCE_TBS_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
