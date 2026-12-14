"""Workload-bound sensitivity replay; not a radio or arbitrary-load trace model.

Reliable forward FIFO with whole-message nonpreemptive service. Zero-delay ideal
reverse ACK; per-route stop-and-wait. Immutable generated snapshots queue rather
than being superseded. Full comparator uses SAME demand-selected snapshots.
"""
import argparse
import bisect
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from udp_fragments import HEADER


def wire_size(encoded,datagram):
    return encoded+math.ceil(encoded/(datagram-HEADER.size))*HEADER.size


def schedule(records,mode,rate_mbps,period_ms,deadline_ms,datagram_bytes):
    pending=[];route_order=defaultdict(int)
    for order,r in enumerate(records):
        key=(str(r['sender']),str(r['receiver']),int(r['scale']))
        sequence=route_order[key];route_order[key]+=1
        encoded=int(r['data_bytes'] if mode=='incremental' else r['masked_full_reference_bytes'])
        pending.append(dict(order=order,key=key,sequence=sequence,record=r,
                            encoded_bytes=encoded,wire_bytes=wire_size(encoded,datagram_bytes)))
    done=defaultdict(int);ack_ready=defaultdict(float);link_ready=0.;events=[]
    while pending:
        eligible=[m for m in pending if m['sequence']==done[m['key']]]
        def ready(m):return max(m['record']['scene_frame']*period_ms,ack_ready[m['key']])
        message=min(eligible,key=lambda m:(ready(m),m['order']))
        pending.remove(message);key=message['key'];r=message['record']
        generated=r['scene_frame']*period_ms;start=max(link_ready,ready(message))
        end=start+message['wire_bytes']*8/(rate_mbps*1000)
        link_ready=end;ack_ready[key]=end;done[key]+=1
        events.append(dict(scene=r['scene'],frame=r['frame'],sender=r['sender'],receiver=r['receiver'],scale=r['scale'],
                           generated_ms=generated,deadline_ms=generated+deadline_ms,completed_ms=end,
                           encoded_bytes=message['encoded_bytes'],version=r['version'],
                           on_time=end<=generated+deadline_ms,queue_wait_ms=start-generated))
    return events


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--messages-jsonl',required=True);p.add_argument('--summary-json',required=True)
    p.add_argument('--frame-period-ms',required=True,type=float)
    p.add_argument('--deadline-ms',required=True,type=float)
    rates=p.add_mutually_exclusive_group(required=True)
    rates.add_argument('--rate-mbps',type=float)
    rates.add_argument('--incremental-load-budget-factor',type=float,
                       help='Budget relative to measured incremental forward offered load under explicit frame-period assumption')
    p.add_argument('--manifest-json',required=True)
    p.add_argument('--datagram-bytes',required=True,type=int)
    p.add_argument('--parameter-source',required=True);p.add_argument('--output-dir',required=True)
    opt=p.parse_args();out=Path(opt.output_dir)
    if out.exists():raise FileExistsError(out)
    rate_input=opt.rate_mbps if opt.rate_mbps is not None else opt.incremental_load_budget_factor
    if not all(math.isfinite(v) and v>0 for v in (opt.frame_period_ms,rate_input)) or not math.isfinite(opt.deadline_ms) or opt.deadline_ms<0:
        raise ValueError('Invalid timing/rate')
    if not HEADER.size<opt.datagram_bytes<=65507 or not opt.parameter_source.strip():raise ValueError('Explicit parameters required')
    path=Path(opt.messages_jsonl);events=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    summary=json.loads(Path(opt.summary_json).read_text())
    manifest=json.loads(Path(opt.manifest_json).read_text());details=manifest['scene_details']
    ends=[];total=0
    for scene in details:total+=scene['reference_frames'];ends.append(total)
    if total!=summary['completed_frames']:raise ValueError('Manifest/evaluation frame count mismatch')
    for event in events:
        index=bisect.bisect_right(ends,event['frame'])
        if index>=len(details) or str(event['scene'])!=str(index) or str(event['receiver'])!=str(details[index]['reference_ego']):
            raise ValueError('Manifest scene/ego identity mismatch')
        event['scene_frame']=event['frame']-(ends[index-1] if index else 0)
    measured_load=sum(wire_size(int(e['data_bytes']),opt.datagram_bytes) for e in events)*8/(total*opt.frame_period_ms*1000)
    rate=opt.rate_mbps if opt.rate_mbps is not None else opt.incremental_load_budget_factor*measured_load
    # len_record/scene boundaries are not in message-only logs. Require each
    # scene's first dataset frame from a separate manifest, not inferred from
    # first communicating frame (which may be later).
    raise_if_missing=[]
    scenes=defaultdict(list)
    for e in events:
        if any(e.get(k,0) for k in ('failed_delta_bytes','udp_retransmissions','audit_retransmissions')) or e.get('forced_refresh'):
            raise ValueError('Clean reliable workload required')
        if 'scene_frame' not in e:raise_if_missing.append(e['scene'])
        scenes[str(e['scene'])].append(e)
    if raise_if_missing:
        raise ValueError('scene_frame missing: export original dataset scene boundaries first; do not infer from first message')
    output={};trace_outputs={}
    for mode in ('full_same_demand','incremental'):
        rows=[]
        for records in scenes.values():rows+=schedule(records,'incremental' if mode=='incremental' else 'full',rate,opt.frame_period_ms,opt.deadline_ms,opt.datagram_bytes)
        trace_outputs[mode]=rows
        output[mode]=dict(messages=len(rows),on_time_messages=sum(r['on_time'] for r in rows),
                          on_time_fraction=sum(r['on_time'] for r in rows)/len(rows),
                          encoded_bytes=sum(r['encoded_bytes'] for r in rows),
                          forward_udp_payload_bytes=sum(wire_size(r['encoded_bytes'],opt.datagram_bytes) for r in rows),
                          max_queue_wait_ms=max(r['queue_wait_ms'] for r in rows))
    report=dict(arguments=vars(opt),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                resolved_forward_budget_mbps=rate,incremental_offered_load_mbps=measured_load,
                dataset_frames=summary['completed_frames'],communicating_frames=len({r['frame'] for r in events}),
                comparison=output,scope='Sensitivity only. Shared forward link reset per scene, immutable FIFO snapshots, per-route ACK dependency, zero encoding/propagation/ideal reverse ACK delay. Late updates still delivered and ACKed. Demand feedback and reverse ACK contention not scheduled; no deadline dropping or history substitution. Frame period/deadline/rate are explicit assumptions, not SEE-V2X measurements. No AP evaluated.')
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    for mode,rows in trace_outputs.items():
        (out/(mode+'_events.json')).write_text(json.dumps(rows),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
