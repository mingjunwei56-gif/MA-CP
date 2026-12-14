"""Replay recorded feature sizes through a logical-time shared link."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from queue_simulator import simulate


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--trace',required=True)
    p.add_argument('--rate-mbps',required=True,type=float)
    p.add_argument('--frame-period-ms',required=True,type=float)
    p.add_argument('--deadline-ms',required=True,type=float)
    p.add_argument('--output-dir',required=True)
    opt=p.parse_args()
    assert opt.frame_period_ms>0 and opt.deadline_ms>=0
    path=Path(opt.output_dir)
    assert not path.exists() or not any(path.iterdir()), 'Use new output directory'
    scenes=defaultdict(list)
    for line in Path(opt.trace).read_text().splitlines():
        event=json.loads(line)
        scenes[event['scenario_index']].append(event)
    assert scenes
    events=[]
    for scene,records in sorted(scenes.items()):
        messages=[]
        for i,r in enumerate(records):
            generated=r['scene_frame']*opt.frame_period_ms
            messages.append(dict(id=f'{scene}:{i}',scenario_index=scene,
                                 frame=r['frame'],agent_slot=r['agent_slot'],scale=r['scale'],
                                 generated_ms=generated,deadline_ms=generated+opt.deadline_ms,bytes=r['bytes']))
        events.extend(simulate(messages,opt.rate_mbps))
    waits=[e['queue_wait_ms'] for e in events]
    sent=[e for e in events if e['status']!='expired_before_send']
    timely=[e for e in events if e['on_time']]
    summary=dict(arguments=vars(opt),messages=len(events),messages_sent=len(sent),
                 messages_on_time=len(timely),on_time_message_fraction=len(timely)/len(events),
                 messages_late=sum(e['status']=='received_late' for e in events),
                 messages_expired_before_send=len(events)-len(sent),
                 offered_bytes=sum(e['bytes'] for e in events),
                 transmitted_bytes=sum(e['bytes'] for e in sent),
                 on_time_bytes=sum(e['bytes'] for e in timely),
                 mean_queue_wait_ms=statistics.mean(waits),max_queue_wait_ms=max(waits),
                 scope='Feature-size trace only, BEFORE selection. Shared FIFO link reset per scene. All feature messages generated at assumed frame instant, zero compute/propagation delay, whole-message service, no preemption/retransmission/loss. No demand or detection messages. Specified frame period is an experiment assumption, not verified dataset timing. AP not evaluated.')
    path.mkdir(parents=True,exist_ok=True)
    (path/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (path/'events.jsonl').open('w',encoding='utf-8') as f:
        for e in events:f.write(json.dumps(e)+'\n')
    print(json.dumps(summary,indent=2));print('QUEUE_TRACE_OK')


if __name__=='__main__':main()
