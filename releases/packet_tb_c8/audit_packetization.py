import argparse
import hashlib
import json
from pathlib import Path
from packetization import pack,unpack


def main():
    p=argparse.ArgumentParser();p.add_argument('--resources-result',type=Path,required=True)
    p.add_argument('--udp-payload-bytes',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError(a.output_dir)
    if not 0<a.udp_payload_bytes<=65499:raise ValueError('Bounded UDP payload required')
    source=json.loads(a.resources_result.read_text(encoding='utf8'))
    payload=bytes(i%256 for i in range(a.udp_payload_bytes));results=[]
    for case in source['cases']:
        blocks=pack(payload,case['tbs_bytes'],sn=7);wire=[b['wire'] for b in blocks]
        if unpack(list(reversed(wire)),sn=7)!=payload:raise AssertionError('Byte roundtrip failed')
        missing=[]
        for i in range(len(wire)):
            if unpack(wire[:i]+wire[i+1:],sn=7) is not None:raise AssertionError('Missing TB delivered partial SDU')
            missing.append(i)
        ledger={k:sum(b[k] for b in blocks) for k in ('rlc_header_bytes','sl_mac_header_bytes','mac_sdu_subheader_bytes','padding_bytes')}
        ledger.update(udp_payload_bytes=len(payload),ipv4_header_bytes=20,udp_header_bytes=8,pdcp_header_bytes=4,
            padded_mac_bytes=sum(map(len,wire)))
        if ledger['padded_mac_bytes']!=sum(v for k,v in ledger.items() if k!='padded_mac_bytes'):raise AssertionError('Byte ledger mismatch')
        results.append(dict(mcs=case['mcs'],tbs_bytes=case['tbs_bytes'],tb_count=len(wire),
            roundtrip_sha256=hashlib.sha256(unpack(wire,sn=7)).hexdigest(),missing_tb_cases_rejected=len(missing),
            ledger=ledger,segments=[{k:v for k,v in b.items() if k!='wire'} for b in blocks]))
    summary=dict(schema='single-datagram-tb-packing-audit-v1',cases=results,
        resources_result_sha256=hashlib.sha256(a.resources_result.read_bytes()).hexdigest(),
        profile='IPv4/UDP,unicast PDCP12(no integrity/cipher),RLC UM12,one RLC PDU per SL MAC TB,no MAC CE,no SDAP modeled',
        scope='Deterministic fixture payload,not actual CoSDH socket bytes. Standards-based selected header formats,not full compliant radio stack/session/window/security. Padded MAC bytes exclude PHY CRC/coded bits/SCI/DMRS already in resource model. No slot timing/error sampling/HARQ/AP change.')
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    for r in results:
        print('MCS:',r['mcs'],'TBS_bytes:',r['tbs_bytes'],'TB_count:',r['tb_count'],'padded_MAC_bytes:',r['ledger']['padded_mac_bytes'])
        print('roundtrip: exact; missing_TB_cases_rejected:',r['missing_tb_cases_rejected'])
    print('PACKET_TB_ROUNDTRIP_OK',a.output_dir/'result.json')


if __name__=='__main__':main()
