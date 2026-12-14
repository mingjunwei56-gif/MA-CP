"""Open-loop real-byte TB erasure replay; never reuses recorded ACK as success."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT,ROOT/'releases/packet_tb_c8'):
    sys.path.insert(0,str(path))
from packetization import pack,unpack
from udp_fragments import fragment,Reassembler

def replay(payload,tbs,p,seed,message_id):
    if not 0<=p<=1:raise ValueError('Invalid TB probability')
    rng=random.Random(seed);assembler=Reassembler(10.);complete=None
    stats=dict(datagrams=0,datagrams_complete=0,tbs=0,tbs_erased=0,padded_mac_bytes=0)
    for packet in fragment(payload,message_id,1200):
        blocks=pack(packet,tbs);stats['datagrams']+=1;received=[]
        for block in blocks:
            stats['tbs']+=1;stats['padded_mac_bytes']+=len(block['wire'])
            if rng.random()<p:stats['tbs_erased']+=1
            else:received.append(block['wire'])
        restored=unpack(received)
        if restored is not None:
            stats['datagrams_complete']+=1
            value=assembler.receive(restored,0.)
            if value is not None:complete=value
    if complete is not None and complete!=payload:raise AssertionError('Reassembly changed bytes')
    return dict(complete=complete is not None,stats=stats)

def load_payload(base,row):
    path=(base/row['path']).resolve()
    if not path.is_relative_to(base.resolve()):raise ValueError('Capture path escapes directory')
    payload=path.read_bytes()
    if len(payload)!=row['application_bytes'] or hashlib.sha256(payload).hexdigest()!=row['sha256']:
        raise ValueError('Capture byte hash/size mismatch')
    return payload

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture-dir',type=Path,required=True)
    p.add_argument('--delivery-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--seed',type=int,default=303);o=p.parse_args()
    cs=o.capture_dir/'result.json';manifest=o.capture_dir/'message_manifest.jsonl'
    ds=o.delivery_dir/'result.json';dt=o.delivery_dir/'delivery_trials.jsonl'
    capture=json.loads(cs.read_text(encoding='utf8'));delivery=json.loads(ds.read_text(encoding='utf8'))
    if capture['status']!='REAL_MESSAGE_BYTES_CAPTURE_OK' or capture['schema']!='real-message-bytes-capture-v1':raise ValueError('Require successful real-byte capture')
    if delivery['schema']!='allocated-delivery-comparison-v1':raise ValueError('Require allocated C16 trial source')
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=capture['message_manifest_sha256']:raise ValueError('Manifest hash mismatch')
    rows=[json.loads(s) for s in manifest.read_text(encoding='utf8').splitlines() if s.strip()]
    trials=[json.loads(s) for s in dt.read_text(encoding='utf8').splitlines() if s.strip()]
    if len(rows)!=capture['messages'] or len(trials)!=delivery['trial_cases']:raise ValueError('Count mismatch')
    if len({r['message_id'] for r in rows})!=len(rows):raise ValueError('Duplicate message IDs')
    payloads={r['message_id']:load_payload(o.capture_dir,r) for r in rows}
    lookup={}
    for r in trials:
        key=(r['frame'],tuple(sorted((str(r['sender']),str(r['receiver'])))),r['assumed_condition'],r['mcs'])
        value=(r['tbs_bytes'],r['reference']['reference_tbler'])
        if key in lookup and lookup[key]!=value:raise ValueError('Ambiguous reciprocal budget')
        lookup[key]=value
    scenarios=sorted({(r['assumed_condition'],r['mcs']) for r in trials});results=[]
    for condition,mcs in scenarios:
        for row in rows:
            key=(row['frame'],tuple(sorted((row['sender'],row['receiver']))),condition,mcs)
            if key not in lookup:raise ValueError(('Missing actual route/frame budget',key))
            tbs,probability=lookup[key]
            identity=[condition,mcs,row['message_id'],row['sha256'],o.seed]
            seed=int.from_bytes(hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).digest()[:8],'big')
            result=replay(payloads[row['message_id']],tbs,probability,seed,row['message_id'])
            results.append(dict(message_id=row['message_id'],kind=row['kind'],sender=row['sender'],receiver=row['receiver'],
                frame=row['frame'],assumed_condition=condition,mcs=mcs,tbs_bytes=tbs,reference_tbler=probability,
                application_bytes=row['application_bytes'],source_sha256=row['sha256'],seed=seed,**result))
    groups=[]
    for condition,mcs in scenarios:
        chosen=[r for r in results if (r['assumed_condition'],r['mcs'])==(condition,mcs)]
        by_kind={}
        for r in chosen:
            g=by_kind.setdefault(r['kind'],dict(messages=0,complete=0,incomplete=0,application_bytes=0,padded_mac_bytes=0))
            g['messages']+=1;g['complete']+=int(r['complete']);g['incomplete']+=int(not r['complete'])
            g['application_bytes']+=r['application_bytes'];g['padded_mac_bytes']+=r['stats']['padded_mac_bytes']
        groups.append(dict(assumed_condition=condition,mcs=mcs,messages=len(chosen),
            complete=sum(r['complete'] for r in chosen),incomplete=sum(not r['complete'] for r in chosen),by_kind=by_kind,
            tbs=sum(r['stats']['tbs'] for r in chosen),tbs_erased=sum(r['stats']['tbs_erased'] for r in chosen),
            padded_mac_bytes=sum(r['stats']['padded_mac_bytes'] for r in chosen)))
    summary=dict(schema='open-loop-real-byte-channel-replay-v1',captured_messages=len(rows),scenarios=groups,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (cs,manifest,ds,dt)},
        scope='Actual captured submitted bytes, one attempt per recorded submission. Open-loop, not causal protocol replay: sends recorded controls/ACKs even if dependencies fail; no ACK interpreted as confirmation, no new retries/cache/AP. Same conditional reciprocal flat link budget for both directions, independent TB erasures. UF01 datagrams1200 maximum, C8 per-datagram isolated RLC fixture. All TBs charged even after incomplete message. Padded MAC bytes exclude physical coding/SCI resources. No timing/sockets/MAC/HARQ/control-channel failure/PC5 calibration.')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (o.output_dir/'message_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    for g in groups:print(g['assumed_condition'],'MCS',g['mcs'],'complete/incomplete:',g['complete'],g['incomplete'],'TB_erased/attempted:',g['tbs_erased'],g['tbs'],'padded_MAC_bytes:',g['padded_mac_bytes'])
    print('REAL_BYTE_CHANNEL_REPLAY_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
