"""Audit archived evidence without extracting or changing original files."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--output-dir',required=True)
    opt=p.parse_args();out=Path(opt.output_dir)
    if out.exists():raise FileExistsError(out)
    checks=[];tables=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    with tarfile.open(opt.archive,'r:gz') as tar:
        names=set(tar.getnames())
        def read(name):return json.load(tar.extractfile('cosdh_platform/'+name))
        manifest=json.load(tar.extractfile('evidence_manifest.json'))
        for entry in manifest['files']:
            data=tar.extractfile('cosdh_platform/'+entry['path']).read()
            check('hash:'+entry['path'],len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256'])
        results={}
        for run in manifest['present_runs']:
            path='runs/'+run+'/result.json'
            if 'cosdh_platform/'+path not in names:continue
            result=read(path);results[run]=result
            events_path='cosdh_platform/runs/'+run+'/incremental_messages.jsonl'
            events=[json.loads(line) for line in tar.extractfile(events_path) if line.strip()]
            totals=result['incremental_transport']
            check(run+':message count',len(events)==totals['messages'])
            check(run+':modes',sum(e['mode']=='full' for e in events)==totals['full_messages'] and sum(e['mode']=='delta' for e in events)==totals['delta_messages'])
            for key in ('data_bytes','ack_bytes','nack_bytes','failed_delta_bytes','positions','full_reference_bytes'):
                check(run+':sum '+key,sum(e[key] for e in events)==totals[key])
            check(run+':total includes demand',sum(e['total_application_bytes'] for e in events)+totals.get('demand_request_bytes',0)==totals['total_application_bytes'])
            check(run+':bitwise flags',all(e['bitwise_equal'] for e in events) and totals['bitwise_verified_messages']==len(events))
            tables.append(dict(run=run,frames=result['completed_frames'],ap50=result['ap50'],ap70=result['ap70'],
                               data_bytes=totals['data_bytes'],application_bytes=totals['total_application_bytes'],
                               prediction_verified_frames=result['incremental_prediction_verified_frames']))
        a=results['inc02_lossless_full'];b=results['inc04_demand_full']
        check('full runs GT/AP match',all(a[k]==b[k] for k in ('completed_frames','gt_sha256','ap30','ap50','ap70')))
        clean=results['inc09_deadline_clean']
        check('all-on-time gate prediction equivalence',clean['incremental_prediction_verified_frames']==10 and clean['incremental_prediction_max_abs_difference']==0 and clean['deadline_fusion_audit']['messages_excluded']==0)
        check('single late feature excluded',results['inc09_deadline_late']['deadline_fusion_audit']['messages_excluded']==1)
        udp=results['inc08_udp_process_smoke']
        check('UDP process reference equivalence',udp['udp_loopback']['separate_receiver_process'] and udp['incremental_prediction_verified_frames']==10 and udp['incremental_prediction_max_abs_difference']==0)
        queue=read('runs/inc11_budget_replay/summary.json')
        from replay_incremental_budget import wire_size
        source_events=[json.loads(line) for line in tar.extractfile('cosdh_platform/runs/inc04_demand_full/incremental_messages.jsonl') if line.strip()]
        check('queue input trace hash',hashlib.sha256(tar.extractfile('cosdh_platform/runs/inc04_demand_full/incremental_messages.jsonl').read()).hexdigest()==queue['input_sha256'])
        for mode,field in (('full_same_demand','masked_full_reference_bytes'),('incremental','data_bytes')):
            rows=read('runs/inc11_budget_replay/'+mode+'_events.json');expected=queue['comparison'][mode]
            check(mode+':queue messages/on-time',len(rows)==expected['messages'] and sum(r['on_time'] for r in rows)==expected['on_time_messages'])
            check(mode+':queue encoded total',sum(e[field] for e in source_events)==expected['encoded_bytes'])
            check(mode+':queue fragment accounting',sum(wire_size(e[field],queue['arguments']['datagram_bytes']) for e in source_events)==expected['forward_udp_payload_bytes'])
        differences=[]
        root=Path(__file__).resolve().parent
        for entry in manifest['files']:
            local=root/entry['path']
            if '/' not in entry['path'] and entry['path'].endswith('.py') and local.exists():
                if hashlib.sha256(local.read_bytes()).hexdigest()!=entry['sha256']:differences.append(entry['path'])
        report=dict(status='ARCHIVED_EVIDENCE_AUDIT_PASSED',checks_passed=len(checks),checks=checks,
                    results=tables,current_local_vs_archived_remote_source_differences=differences,
                    app_saving_vs_unmasked_reference=1-b['incremental_total_ratio'],
                    forward_saving_same_demand=1-queue['comparison']['incremental']['forward_udp_payload_bytes']/queue['comparison']['full_same_demand']['forward_udp_payload_bytes'],
                    limitations=['Archive source is collection-time snapshot, not per-run version proof.',
                                 'Current local source can include later unuploaded work. Do not overwrite archived remote code.',
                                 'Checkpoint hash, complete original environment and original baseline outputs are not established by this archive alone.',
                                 'Internal consistency does not validate real wireless capacity, full-test per-prediction equivalence or deployment performance.'])
    out.mkdir(parents=True)
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('checks','results')},indent=2))


if __name__=='__main__':main()
