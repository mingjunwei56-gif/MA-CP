"""Read-only diagnosis of existing budget replay; no scheduler/policy changes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def percentile(values,p):
    values=sorted(values)
    return values[round((len(values)-1)*p)] if values else None


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',required=True);p.add_argument('--manifest-json',required=True)
    p.add_argument('--output-dir',required=True);opt=p.parse_args()
    root=Path(opt.run_dir);out=Path(opt.output_dir)
    if out.exists():raise FileExistsError(out)
    summary_path=root/'summary.json';summary=json.loads(summary_path.read_text())
    manifest=json.loads(Path(opt.manifest_json).read_text())
    period=summary['arguments']['frame_period_ms'];rate=summary['resolved_forward_budget_mbps']
    datagram=summary['arguments']['datagram_bytes']
    from replay_incremental_budget import wire_size
    results=[];checks={};sources={}
    for mode in ('full_same_demand','incremental'):
        path=root/(mode+'_events.json');rows=json.loads(path.read_text())
        sources[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        expected=summary['comparison'][mode]
        if len(rows)!=expected['messages'] or sum(r['on_time'] for r in rows)!=expected['on_time_messages']:
            raise ValueError('Event/summary totals mismatch')
        checks[mode]='message count and on-time count match source summary'
        for index,scene in enumerate(manifest['scene_details']):
            records=[r for r in rows if str(r['scene'])==str(index)]
            if not records:continue
            waits=[r['queue_wait_ms'] for r in records]
            ages=[r['completed_ms']-r['generated_ms'] for r in records]
            frames={}
            for r in records:
                frames.setdefault(r['frame'],[]).append(r)
            volumes=[sum(wire_size(r['encoded_bytes'],datagram) for r in rs) for rs in frames.values()]
            total_bytes=sum(volumes);window=scene['reference_frames']*period
            offered=total_bytes*8/(window*1000)
            results.append(dict(mode=mode,scene_index=index,scene_id=scene['scene_id'],
                dataset_frames=scene['reference_frames'],communicating_frames=len(frames),
                messages=len(records),on_time_messages=sum(r['on_time'] for r in records),
                on_time_fraction=sum(r['on_time'] for r in records)/len(records),
                forward_udp_payload_bytes=total_bytes,scene_offered_mbps=offered,
                scene_offered_to_budget_ratio=offered/rate,
                active_frame_bytes_p50=percentile(volumes,.5),active_frame_bytes_p95=percentile(volumes,.95),
                active_frame_bytes_max=max(volumes),
                queue_wait_ms_p50=percentile(waits,.5),queue_wait_ms_p95=percentile(waits,.95),queue_wait_ms_max=max(waits),
                completion_age_ms_p50=percentile(ages,.5),completion_age_ms_p95=percentile(ages,.95),
                scene_end_tail_ms=max(0,max(r['completed_ms'] for r in records)-window)))
    report=dict(source_summary=str(summary_path),source_hashes=sources,consistency_checks=checks,
                analysis='Descriptive per-scene analysis only; no policy changes or causal attribution.',
                limitations=['Offered/budget ratio uses assumed frame period, not measured radio utilization.',
                             'Percentiles are message-weighted; message on-time fraction is not frame utility or AP.',
                             'Scene tail uses nominal last-frame generation plus one frame period; no physical capture-end claim.'],
                by_scene=results)
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    with (out/'by_scene.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    print(json.dumps(dict(consistency_checks=checks,highest_incremental_queue_wait=sorted(
        [r for r in results if r['mode']=='incremental'],key=lambda r:r['queue_wait_ms_max'],reverse=True)[:3]),indent=2))


if __name__=='__main__':main()
