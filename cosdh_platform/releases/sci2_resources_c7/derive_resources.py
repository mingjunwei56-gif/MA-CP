import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'resource_tbs_c6'))
from tbs import resource_tbs,RATE1024
from sci2 import tbs_sci2_symbols,FIELDS_2A


def derive(profile,mcs,beta_index,scaling):
    args=dict(profile['inputs']);args.pop('sci2_modulation_symbols')
    # TS38.212: sum M_sc^SCI2(l) = scheduled subcarriers minus PSCCH region.
    eligible=12*(args['sl_length_symbols']-2-args['psfch_symbols'])*args['allocated_prbs']-args['pscch_total_re']
    control=tbs_sci2_symbols(rate1024=RATE1024[mcs],beta_index=beta_index,scaling=scaling,eligible_re=eligible)
    result=resource_tbs(**args,mcs=mcs,sci2_modulation_symbols=control['sci2_symbols_for_tbs'])
    return dict(mcs=mcs,**control,**result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--resource-json',type=Path,required=True)
    p.add_argument('--beta-index',type=int,required=True);p.add_argument('--scaling',required=True)
    p.add_argument('--mcs',nargs='+',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    profile=json.loads(a.resource_json.read_text(encoding='utf8'))
    if any(not 0<=m<=28 for m in a.mcs):raise ValueError('MCS table1 indices0..28')
    cases=[derive(profile,m,a.beta_index,a.scaling) for m in a.mcs]
    summary=dict(schema='sci2-derived-resource-tbs-v1',cases=cases,resource_profile=profile,sci2_fields=FIELDS_2A,
        selected_beta_index=a.beta_index,selected_scaling=a.scaling,
        resource_profile_sha256=hashlib.sha256(a.resource_json.read_bytes()).hexdigest(),
        sources=['TS38.212V16.5.0 8.4.1.1,8.4.4','TS38.213V16.12.0 table9.3-2',
                 'TS38.211V16.2.0 8.3.1.2','TS38.214V16.16.0 8.1.3.2'],
        scope='SCI2 resource count derived for TBS(gamma0). Beta/scaling and10PRBgrant remain explicit configuration cases,not device/RRC measurements. Full SCI encoding/mapping/BLER,MAC/RLC and packet simulation absent. Inherited hand-filled40SCI2 symbols ignored,not reused.')
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    for r in cases:print('MCS:',r['mcs'],'SCI2_RE_for_TBS:',r['sci2_symbols_for_tbs'],'data_RE:',r['data_re'],'TBS_bytes:',r['tbs_bytes'])
    print('SCI2_format2A_bits:',sum(FIELDS_2A.values()),'CRC_bits: 24; gamma_for_TBS: 0')
    print('SCI2_RESOURCE_DERIVATION_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
