"""Lossless compression of authentic C17 supply-confidence messages only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from codec import encode,decode
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT/'releases/byte_replay_c18',ROOT/'releases/channel_interface_v1',ROOT/'releases/resource_clock_c22'):
    sys.path.insert(0,str(path))
from replay_bytes import load_payload
from wire import decode as decode_envelope
from slot_network import service_plan

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture-dir',type=Path,required=True)
    p.add_argument('--frozen-profile',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    source=o.capture_dir/'result.json';mf=o.capture_dir/'message_manifest.jsonl'
    prior=json.loads(source.read_text());profile=json.loads(o.frozen_profile.read_text())
    if prior['status']!='REAL_MESSAGE_BYTES_CAPTURE_OK':raise ValueError('Expected accepted real-byte capture')
    if hashlib.sha256(mf.read_bytes()).hexdigest()!=prior['message_manifest_sha256']:raise ValueError('Manifest hash mismatch')
    rows=[json.loads(s) for s in mf.read_text().splitlines() if s.strip()]
    if len(rows)!=prior['messages']:raise ValueError('Count mismatch')
    tbs=next(c['tbs_bytes'] for c in profile['inherited_tbs_cases'] if c['mcs']==20)
    if profile['inputs']['scs_hz']!=30000:raise ValueError('Timing audit expects frozen30kHz profile')
    results=[]
    for row in rows:
        if row['kind']!='supply_confidence_logits':continue
        payload=load_payload(o.capture_dir,row);meta,arrays=decode_envelope(payload)
        if set(arrays)!={'logits'} or arrays['logits'].dtype.str!='<f4':raise ValueError('Expected original FP32 logits')
        start=time.perf_counter();encoded,stats=encode(payload);encode_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter();restored=decode(encoded);decode_ms=(time.perf_counter()-start)*1000
        if restored!=payload:raise AssertionError('Not bitwise identical')
        newmeta,newarrays=decode_envelope(restored)
        if newmeta!=meta or newarrays['logits'].tobytes()!=arrays['logits'].tobytes():raise AssertionError('Changed confidence input')
        rawplan=service_plan(payload,tbs,0.,.5);newplan=service_plan(encoded,tbs,0.,.5)
        results.append(dict(message_id=row['message_id'],frame=row['frame'],sender=row['sender'],receiver=row['receiver'],
            shape=list(arrays['logits'].shape),source_sha256=row['sha256'],encoded_sha256=hashlib.sha256(encoded).hexdigest(),
            bitwise_verified=True,encode_wall_ms=encode_ms,decode_wall_ms=decode_ms,
            raw_tbs=rawplan['tb_count'],encoded_tbs=newplan['tb_count'],
            raw_service_ms=rawplan['reserved_service_span_ms'],encoded_service_ms=newplan['reserved_service_span_ms'],**stats))
    if not results:raise ValueError('No confidence messages')
    raw=sum(r['original_bytes'] for r in results);compressed=sum(r['encoded_bytes'] for r in results)
    summary=dict(schema='confidence-lossless-byte-audit-v1',messages=len(results),bitwise_verified_messages=len(results),
        original_bytes=raw,encoded_bytes=compressed,encoded_to_original_ratio=compressed/raw,
        raw_tbs=sum(r['raw_tbs'] for r in results),encoded_tbs=sum(r['encoded_tbs'] for r in results),
        service_ms_min=min(r['encoded_service_ms'] for r in results),service_ms_max=max(r['encoded_service_ms'] for r in results),
        modes={name:sum(r['mode']==name for r in results) for name in ('raw','zlib','shuffle4_zlib')},
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (source,mf,o.frozen_profile)},
        scope='Offline authentic confidence CIF1 byte compression only. Header+body included, raw fallback if smaller. Full FP32 logits and metadata restored exactly, so original receiver math inputs unchanged; no online model/AP/latency gain claimed. Per-message isolated0.5ms-slot service estimates; no dependency/ACK/FIFO resimulation. Single CPU wall-time samples diagnostic, not deployed compute calibration. No anchor reduction/quantization/threshold change.')
    o.output_dir.mkdir(parents=True,exist_ok=False);(o.output_dir/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (o.output_dir/'messages.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf8')
    print('confidence_messages/bitwise_verified:',len(results),len(results))
    print('raw/encoded_bytes:',raw,compressed,'ratio:',round(compressed/raw,6),'modes:',summary['modes'])
    print('raw/encoded_TBs:',summary['raw_tbs'],summary['encoded_tbs'],'encoded_service_ms_range:',summary['service_ms_min'],summary['service_ms_max'])
    first=min(results,key=lambda r:(r['frame'],r['message_id']))
    print('first_frame:',first['frame'],'raw/encoded_service_ms:',first['raw_service_ms'],first['encoded_service_ms'])
    print('CONFIDENCE_LOSSLESS_AUDIT_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
