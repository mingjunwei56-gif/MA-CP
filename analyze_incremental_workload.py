"""Compare recorded feature message sizes with a measured application workload.

Reference offered load is NOT capacity. No delay assignment or inferred radio rate.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np
from incremental_codec import IncrementalSession
from udp_fragments import HEADER


def distribution(values):
    s=sorted(values)
    return dict(min=min(s),median=statistics.median(s),mean=statistics.mean(s),max=max(s))


def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--snapshots-npy');group.add_argument('--messages-jsonl')
    p.add_argument('--datagram-bytes',required=True,type=int)
    p.add_argument('--reference-message-bytes',required=True,type=int)
    p.add_argument('--reference-period-ms',required=True,type=float)
    p.add_argument('--reference-source',required=True)
    p.add_argument('--output-dir',required=True)
    opt=p.parse_args();out=Path(opt.output_dir)
    if out.exists():raise FileExistsError(out)
    if not HEADER.size<opt.datagram_bytes<=65507 or opt.reference_message_bytes<=0 or opt.reference_period_ms<=0:
        raise ValueError('Invalid size/period')
    source=Path(opt.snapshots_npy or opt.messages_jsonl)
    if opt.snapshots_npy:
        a=np.load(source,allow_pickle=False)
        if a.ndim!=4 or not len(a):raise ValueError('Expected N x C x H x W')
        session=IncrementalSession();events=[]
        for frame,x in enumerate(a):
            _,stats=session.transmit(('snapshot-route',0),x)
            events.append(dict(frame=frame,**stats))
        scope='Sender snapshot sequence only: one route/scale. Re-encoded CI01; no demand feedback, other scales, late boxes or pose metadata.'
    else:
        events=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        scope='Recorded successful CI01 feature-message events. Assumes no previous retransmission (rejects recovery events). Demand feedback/late boxes/pose metadata excluded.'
    if not events:raise ValueError('Empty input')
    rows=[]
    for event in events:
        if event.get('failed_delta_bytes',0) or event.get('forced_refresh') or event.get('udp_retransmissions',0) or event.get('audit_retransmissions',0):
            raise ValueError('Use clean workload trace; retry wire accounting requires per-attempt sizes')
        size=int(event['data_bytes']);fragments=math.ceil(size/(opt.datagram_bytes-HEADER.size))
        rows.append(dict(frame=event['frame'],mode=event['mode'],encoded_bytes=size,
                         udp_data_datagrams=fragments,
                         udp_data_payload_bytes=size+fragments*HEADER.size,
                         ack_bytes=event.get('ack_bytes',0)))
    per_frame={}
    for row in rows:
        f=row['frame'];per_frame[f]=per_frame.get(f,0)+row['udp_data_payload_bytes']+row['ack_bytes']
    offered=opt.reference_message_bytes*1000/opt.reference_period_ms
    report=dict(input=str(source.resolve()),input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope=scope,messages=len(rows),frames=len(per_frame),
        encoded_message_bytes=distribution([r['encoded_bytes'] for r in rows]),
        fragments_per_message=distribution([r['udp_data_datagrams'] for r in rows]),
        total_udp_data_payload_bytes=sum(r['udp_data_payload_bytes'] for r in rows),
        total_fragment_header_bytes=sum(r['udp_data_datagrams']*HEADER.size for r in rows),
        total_ack_bytes=sum(r['ack_bytes'] for r in rows),
        feature_plus_ack_bytes_per_frame=distribution(list(per_frame.values())),
        reference_source=opt.reference_source,reference_message_bytes=opt.reference_message_bytes,
        reference_period_ms=opt.reference_period_ms,reference_offered_bytes_per_second=offered,
        reference_offered_mbps=offered*8/1e6,
        datagram_bytes=opt.datagram_bytes,
        datagram_size_matches_reference=opt.datagram_bytes==opt.reference_message_bytes,
        size_only_equivalent_reference_messages=distribution([r['udp_data_payload_bytes']/opt.reference_message_bytes for r in rows]),
        limitations=['Reference rate is generated application offered load, not available link capacity.',
                     'No CoSDH frame period assumed; no required Mbps or completion latency inferred.',
                     'Larger messages span many datagrams; preserve packet timing/dependence if later building a trace model.',
                     'UDP/IP/link-layer headers excluded. Test fragment headers included.',
                     'Existing 1200-byte UDP datagrams do not match the 1000-byte measurement workload unless explicitly changed.'])
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    (out/'message_sizes.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
