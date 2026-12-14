"""Read-only first-frame prerequisite timing audit; no model/network rerun."""
import argparse
import hashlib
import json
from pathlib import Path

REQUIRED=('receiver_pose','sender_pose_alignment','session_config','demand_feedback',
          'request_alignment_context','supply_confidence_logits','feature_update','late_detection_candidates')

def analyze(plans,events,deadline,frame=0):
    if len({p['message_id'] for p in plans})!=len(plans):raise ValueError('Duplicate service plans')
    if len({e['message_id'] for e in events})!=len(events):raise ValueError('Duplicate receipt events')
    plan_map={p['message_id']:p for p in plans};event_map={e['message_id']:e for e in events}
    for e in events:
        p=plan_map.get(e['message_id'])
        if p is None or e['completed_ms']!=p['last_tb_finish_ms']:raise ValueError('Receipt/service mismatch')
        if any(d not in event_map or event_map[d]['completed_ms']>e['tx_start_ms'] for d in e['dependencies']):
            raise ValueError('Dependency not received before send')
    groups=[]
    for kind in REQUIRED:
        chosen=[p for p in plans if p['frame']==frame and p['kind']==kind]
        receipts=[event_map[p['message_id']] for p in chosen if p['message_id'] in event_map]
        ontime=[e for e in receipts if e['completed_ms']<=deadline]
        groups.append(dict(kind=kind,scheduled_attempts=len(chosen),received_by_cut=len(ontime),
            first_start_ms=min((p['first_grant_ms'] for p in chosen),default=None),
            first_planned_finish_ms=min((p['last_tb_finish_ms'] for p in chosen),default=None),
            first_recorded_receipt_ms=min((e['completed_ms'] for e in receipts),default=None),
            tb_count_first_attempt=chosen[0]['tb_count'] if chosen else None,
            status='received_by_cut' if ontime else 'scheduled_but_not_received_by_cut' if chosen else 'not_scheduled_in_recorded_plans'))
    crossing=[p for p in plans if p['first_grant_ms']<=deadline<p['last_tb_finish_ms']]
    if len(crossing)>1:raise ValueError('Overlapping service at deadline')
    before=[p for p in plans if p['first_grant_ms']<deadline]
    return dict(frame=frame,deadline_ms=deadline,prerequisites=groups,
        active_service_at_deadline=crossing,scheduled_before_deadline=before,
        missing_by_deadline=[g['kind'] for g in groups if g['received_by_cut']==0],
        limitations='not_scheduled means absent from service plans, not proof never submitted. First completion is not all scales/routes. Shared session_config may be keyed to its initial frame; inspect flow states. Retries must be confirmed by control transfer attempt counters, not inferred solely from equal kind.')

def read_rows(path):return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]

def main():
    p=argparse.ArgumentParser();p.add_argument('--model-run',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    paths={name:o.model_run/name for name in ('result.json','slot_service_plans.jsonl','event_timeline.jsonl','frame_clock.jsonl','used_features.jsonl','used_late.jsonl')}
    prior=json.loads(paths['result.json'].read_text(encoding='utf8'))
    if prior['schema']!='real-model-reserved-slot-channel-v1':raise ValueError('Require C23 result')
    clocks=read_rows(paths['frame_clock.jsonl']);cuts=[r['time_ms'] for r in clocks if r['frame']==0 and r['kind']=='deadline']
    if len(cuts)!=1:raise ValueError('Missing or ambiguous first-frame cutoff')
    result=analyze(read_rows(paths['slot_service_plans.jsonl']),read_rows(paths['event_timeline.jsonl']),cuts[0])
    control=[]
    for sender,state in prior['route_states_at_final_deadline'].items():
        control.extend(dict(sender=sender,**t) for t in state['control_transfers'] if t['frame']==0)
    result.update(schema='first-frame-slot-audit-v1',first_frame_controls_at_final_run_cut=control,
        controls_note='Transfer state/attempt count recorded at FINAL run cut, not reconstructed state at first-frame deadline.',
        first_frame_feature_views=[r for r in read_rows(paths['used_features.jsonl']) if r['frame']==0],
        first_frame_late_views=[r for r in read_rows(paths['used_late.jsonl']) if r['frame']==0],
        source_result_sha256=hashlib.sha256(paths['result.json'].read_bytes()).hexdigest(),
        input_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in paths.items()},
        scope='Read-only existing first-frame service/receipt evidence. No parameter changes, AP/network rerun or backlog sweep. Slot plan finish is future reservation if not completed; no physical measurement or attribution beyond observed events.')
    o.output_dir.mkdir(parents=True,exist_ok=False);(o.output_dir/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('frame:0 deadline_ms:',cuts[0])
    for g in result['prerequisites']:print(g['kind'],'start/finish/receipt:',g['first_start_ms'],g['first_planned_finish_ms'],g['first_recorded_receipt_ms'],'received_by_cut:',g['received_by_cut'],'scheduled:',g['scheduled_attempts'])
    for a in result['active_service_at_deadline']:print('active_at_cut:',a['kind'],'frame:',a['frame'],'start/finish:',a['first_grant_ms'],a['last_tb_finish_ms'],'TBs:',a['tb_count'])
    print('frame0_control_attempts_at_final_cut:',[(t['sender'],t['kind'],t['attempts']) for t in control])
    print('FIRST_FRAME_SLOT_AUDIT_OK',o.output_dir/'result.json')

if __name__=='__main__':main()
