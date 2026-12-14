"""Closed-loop feature-only replay from clean-capture decoded source snapshots."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from closed_network import ROOT,ClosedNetwork
for path in (ROOT/'releases/byte_replay_c18',ROOT/'releases/channel_interface_v1'):
    sys.path.insert(0,str(path))
from replay_bytes import load_payload
from wire import decode
from incremental_codec import HEADER,route_id
from reliable_incremental import ReceiverEndpoint
from recovery_link import RecoveryLink

def recover_sources(base,records):
    payloads={r['message_id']:load_payload(base,r) for r in records};scenes=set()
    for payload in payloads.values():
        if payload[:4]==b'CIF1':
            meta,_=decode(payload)
            if 'scene' in meta:scenes.add(str(meta['scene']))
    decoders={};sources=[]
    for row in sorted(records,key=lambda r:r['message_id']):
        if row['kind']!='feature_update':continue
        payload=payloads[row['message_id']]
        fields=HEADER.unpack_from(payload)
        keys=[(scene,row['sender'],row['receiver'],scale) for scene in scenes for scale in range(3)
              if route_id((scene,row['sender'],row['receiver'],scale))==fields[7]]
        if len(keys)!=1:raise ValueError('Cannot uniquely resolve actual feature route')
        key=keys[0];endpoint=decoders.setdefault(key,ReceiverEndpoint(key));array,_=endpoint.receive(payload)
        if array is not None:sources.append(dict(key=key,frame=row['frame'],array=array,source_message_id=row['message_id']))
    if not sources:raise ValueError('No real feature snapshots')
    return sources

def run_route(sources,tbs,probability,seed,drop_first_kind=None):
    network=ClosedNetwork(tbs,probability,seed,drop_first_kind)
    link=RecoveryLink(network,sources[0]['key'],retry_timeout_ms=100.,max_attempts=3)
    verified=0;skipped=0
    for source in sources:
        if link.failed is not None:skipped+=1;continue
        link.enqueue(source['array'],frame=source['frame'])
        network.advance_to(network.now_ms+1000.)
        if link.current is None:
            restored=link.deliveries[source['frame']]['array']
            if restored.tobytes()!=source['array'].tobytes() or link.sender.base[1].tobytes()!=source['array'].tobytes():raise AssertionError('Acknowledged cache differs')
            verified+=1
    return dict(key=list(sources[0]['key']),source_snapshots=len(sources),verified_snapshots=verified,
        skipped_after_failure=skipped,recovery=link.summary(),counts=network.counts,
        jobs=[{k:j[k] for k in ('message_id','kind','frame','application_bytes','state','generated_ms','completed_ms')} for j in network.jobs.values()],events=link.events)

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture-dir',type=Path,required=True)
    p.add_argument('--delivery-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    cs=o.capture_dir/'result.json';mf=o.capture_dir/'message_manifest.jsonl';ds=o.delivery_dir/'result.json';tf=o.delivery_dir/'delivery_trials.jsonl'
    capture=json.loads(cs.read_text());delivery=json.loads(ds.read_text())
    if capture['status']!='REAL_MESSAGE_BYTES_CAPTURE_OK' or delivery['schema']!='allocated-delivery-comparison-v1':raise ValueError('Expected accepted capture/C16')
    if hashlib.sha256(mf.read_bytes()).hexdigest()!=capture['message_manifest_sha256']:raise ValueError('Manifest hash differs')
    records=[json.loads(s) for s in mf.read_text().splitlines() if s.strip()]
    if len(records)!=capture['messages']:raise ValueError('Capture count mismatch')
    sources=recover_sources(o.capture_dir,records);trials=[json.loads(s) for s in tf.read_text().splitlines() if s.strip()]
    grouped={}
    for s in sources:grouped.setdefault(s['key'],[]).append(s)
    scenarios=[]
    for condition,mcs in sorted({(r['assumed_condition'],r['mcs']) for r in trials}):
        routes=[]
        for key,items in grouped.items():
            matches=[r for r in trials if r['assumed_condition']==condition and r['mcs']==mcs and
                     {str(r['sender']),str(r['receiver'])}=={key[1],key[2]} and r['frame'] in {s['frame'] for s in items}]
            if {r['frame'] for r in matches}!={s['frame'] for s in items}:raise ValueError('Missing route/frame budget')
            configs={(r['tbs_bytes'],r['reference']['reference_tbler']) for r in matches}
            if len(configs)!=1:raise ValueError('This bounded pilot requires constant TBLER/TBS per route; no averaging')
            tbs,probability=next(iter(configs));seed=int.from_bytes(hashlib.sha256(json.dumps([key,condition,mcs,303]).encode()).digest()[:8],'big')
            routes.append(run_route(items,tbs,probability,seed))
        scenarios.append(dict(condition=condition,mcs=mcs,routes=routes))
    result=dict(schema='closed-real-feature-recovery-v1',source_snapshots=len(sources),scenarios=scenarios,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (cs,mf,ds,tf)},
        scope='Feature-only closed-loop protocol pilot. Decode clean capture in isolated source-extraction cache to obtain oracle source snapshots; receiver cannot read it. Existing RecoveryLink re-encodes against newly acknowledged base; newly generated ACK/NACK crosses TB carrier, recorded ACK ignored. Sequential snapshots, ideal preprovisioned routes/control, reciprocal constant flat TBLER, independent TB erasures, virtual100ms timeout/3attempt diagnostic bound. No physical latency/deadline/MAC/HARQ/SCI failure/full-vs-delta/AP. Source extraction is not online sender implementation. Per-datagram C8 RLC fixture; full route failure skips future snapshots explicitly.')
    o.output_dir.mkdir(parents=True,exist_ok=False);(o.output_dir/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    for s in scenarios:
        routes=s['routes'];print(s['condition'],'MCS',s['mcs'],'verified:',sum(r['verified_snapshots'] for r in routes),'failed_routes:',sum(r['recovery']['failed'] is not None for r in routes),'skipped:',sum(r['skipped_after_failure'] for r in routes),'attempts:',sum(r['recovery']['attempts'] for r in routes),'MAC_bytes:',sum(r['counts']['padded_mac_bytes'] for r in routes))
    print('CLOSED_REAL_FEATURE_RECOVERY_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
