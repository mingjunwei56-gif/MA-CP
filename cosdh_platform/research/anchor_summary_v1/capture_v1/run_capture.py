"""Observe the SAME30 agent frames; require old frame/result/packet bytes unchanged."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from capture_release import HERE,PARENT,verify,verify_reference,sha
from recorder import CaptureAdapter


def check_reproduction(source,output,reference,count):
    expected={k:v for k,v in reference['source_sha256'].items() if k!='provenance.json'}
    for name,value in expected.items():
        if sha(output/name)!=value:raise AssertionError('Original result/frame/summary bytes differ: '+name)
    records=[json.loads(x) for x in (output/'capture_frames.jsonl').read_text(encoding='utf-8').splitlines()]
    old=[json.loads(x) for x in (source/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(records)!=len(old) or count!=len(old):raise AssertionError('Capture row count differs')
    for capture,row in zip(records,old):
        context=capture['context']
        for key in ('condition','frame','sender_id','receiver_id'):
            if context[key]!=row[key]:raise AssertionError('Capture route/order differs')
        for key in ('registration','metric_before','metric_after'):
            if capture[key]!=row[key]:raise AssertionError('Capture numerical audit differs: '+key)
    return len(records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=('plan','smoke'),default='plan')
    parser.add_argument('--source-run',type=Path,default=PARENT/'runs/smoke_20261207_022644')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    manifest=verify()
    if args.task=='plan':
        print('Read-only observer of original v1; same3 conditions x10 frames. No settings/model edits or training.')
        print('Requires exact original result.json,frames.jsonl and30 summary packets; mismatch stops capture acceptance.')
        return
    if os.environ.get('PYTHONHASHSEED')!='0':
        os.execve(sys.executable,[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED='0'))
    source=args.source_run.resolve()
    reference=verify_reference(source)
    sys.path.insert(0,str(PARENT))
    import run_geometry as pilot
    output=(args.output_dir or HERE/'runs'/('capture_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if output.exists():raise FileExistsError(output)
    def context(frame):
        if frame.f_code is not pilot.main.__code__:raise AssertionError('Unexpected registration caller')
        values=frame.f_locals
        # Whitelisted context only. Do not read truth/snapshot/GT from caller.
        return dict(condition=values['condition'],frame=values['index'],
            sender_id=str(values['ids'][values['agent']]),receiver_id=str(values['ids'][0]),
            lidar_range=list(values['bounds']),receiver_raw_anchors=values['local'][0])
    adapter=CaptureAdapter(pilot,output,context)
    argv=sys.argv
    try:
        sys.argv=[str(PARENT/'run_geometry.py'),'--task','smoke','--output-dir',str(output)]
        with adapter.installed():pilot.main()
        count=check_reproduction(source,output,reference,adapter.count)
        verify_reference(source)
        verify()
    except BaseException:
        if output.exists():
            (output/'capture_failed.txt').write_text('Capture not accepted. Inspect traceback; original evidence preserved. No AP or model improvement claim.\n',encoding='utf-8')
        raise
    finally:
        sys.argv=argv
    report=dict(status='ANCHOR_CORRESPONDENCE_CAPTURE_OK',source_run=str(source),frames_per_condition=10,
        captured_agent_frames=count,original_frames_jsonl_bytewise_equal=True,original_result_json_bytewise_equal=True,
        original_summary_packets_bitwise_verified=len(reference['source_sha256'])-3,
        original_reference_sha256=reference['source_sha256'],capture_release_sha256=manifest,
        capture_files_sha256={name:sha(output/name) for name in ('correspondences.zip','capture_frames.jsonl','provenance.json')},
        scope='Same algorithm and30 original agent frames; source/target anchors, exact original matches/refit mask, actual correction packet and evaluation-only clean transform captured. No new method, AP, training or gate modification.')
    (output/'capture_result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('original_frames/result/summary_bitwise:',True,True,report['original_summary_packets_bitwise_verified'])
    print(report['status'],'captured_agent_frames:',count,'full_result:',output/'capture_result.json',flush=True)


if __name__=='__main__':main()
