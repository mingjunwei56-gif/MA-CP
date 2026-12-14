"""Save bounded resource-clock arithmetic fixtures; no new traffic replay."""
import argparse
import hashlib
import json
from pathlib import Path
from slot_network import ROOT,service_plan

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    fp=ROOT/'runs/channel14_resource_power/profile.json';gp=Path(__file__).with_name('grant_policy.json')
    frozen=json.loads(fp.read_text());policy=json.loads(gp.read_text())
    if frozen['inputs']['scs_hz']!=30000:raise ValueError('This audit fixture expects frozen mu1 profile')
    cases=[dict(mcs=c['mcs'],application_bytes=size,**service_plan(bytes(size),c['tbs_bytes'],0.,.5,policy['grant_period_slots']))
           for c in frozen['inherited_tbs_cases'] for size in (1172,1200)]
    result=dict(schema='conditional-resource-clock-audit-v1',slot_ms=.5,cases=cases,policy=policy,
        sources=[dict(url='https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/16.02.00_60/ts_138211v160200p.pdf',clauses=['4.3.2 table4.3.2-1','8.2.3.2'],basis='mu1 has two slots per1ms subframe; sidelink references same slot structure')],
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (fp,gp)},
        scope='Arithmetic fixtures only. Every slot granting one10PRB TB to shared link is explicit scheduler assumption, not guaranteed standard behavior. No AP or real-message replay. No contention/HARQ/resource pool/switching delay. Actual app includes UF0128byte header, then C8 protocol packing.')
    o.output_dir.mkdir(parents=True,exist_ok=False);(o.output_dir/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    for c in cases:print('MCS',c['mcs'],'app_bytes',c['application_bytes'],'TBs',c['tb_count'],'finish_ms',c['last_tb_finish_ms'])
    print('RESOURCE_CLOCK_AUDIT_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
