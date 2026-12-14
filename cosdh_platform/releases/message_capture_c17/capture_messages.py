"""Observe immutable submitted bytes during exact B11 clean-run argument replay."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[2]

def replay_argv(entry,args):
    argv=[str(entry)]
    for key,value in args.items():
        if value is None:continue
        argv.extend(['--'+key.replace('_','-') if key!='model_dir' else '--model_dir',str(value)])
    return argv

def main():
    p=argparse.ArgumentParser();p.add_argument('--accepted-clean-result',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    accepted_path=o.accepted_clean_result.resolve();prior=json.loads(accepted_path.read_text(encoding='utf8'))
    if prior.get('acceptance_case')!='clean' or prior.get('completed_frames')!=10:raise ValueError('Require accepted B11 clean10 result')
    if prior.get('prediction_verified_frames')!=10 or prior.get('prediction_max_abs_difference')!=0.:raise ValueError('Require exact clean acceptance')
    for path in (ROOT/'releases/general_comm_events_v1',ROOT/'releases/general_comm_recovery_b9'):
        sys.path.insert(0,str(path))
    from recovery_network import RecoveryNetwork
    dest=o.output_dir.resolve();dest.mkdir(parents=True,exist_ok=False);blob_dir=dest/'bytes';blob_dir.mkdir()
    records=[];original=RecoveryNetwork.submit
    def observed(self,**kwargs):
        payload=kwargs['payload']
        if not isinstance(payload,bytes):raise ValueError('Expected actual immutable message bytes')
        message_id=original(self,**kwargs)
        filename=f'{message_id:06d}.bin';path=blob_dir/filename
        path.write_bytes(payload)
        if path.read_bytes()!=payload:raise AssertionError('Capture roundtrip differs')
        records.append(dict(message_id=message_id,kind=kwargs['kind'],sender=str(kwargs['sender']),
            receiver=str(kwargs['receiver']),frame=kwargs['frame'],generated_ms=kwargs['generated_ms'],
            dependencies=list(kwargs.get('dependencies',())),application_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),path='bytes/'+filename))
        return message_id
    RecoveryNetwork.submit=observed
    args=dict(prior['arguments']);args['output_dir']=str(dest/'model_run')
    if args.get('case')!='clean':raise ValueError('No faults in capture run')
    argv=replay_argv(ROOT/'releases/general_comm_acceptance_b11/evaluate_acceptance.py',args)
    oldargv=sys.argv;status='incomplete'
    try:
        sys.argv=argv
        # B11 verifier imports beside its entry point.
        sys.path.insert(0,str(Path(argv[0]).parent))
        runpy.run_path(argv[0],run_name='__main__')
        current=json.loads((dest/'model_run/result.json').read_text(encoding='utf8'))
        for key in ('gt_sha256','config_sha256','checkpoint_sha256','completed_frames','ap30','ap50','ap70'):
            if current[key]!=prior[key]:raise AssertionError(('Accepted result changed',key))
        if current['prediction_verified_frames']!=10 or current['prediction_max_abs_difference']!=0.:raise AssertionError('Prediction mismatch')
        if len({r['message_id'] for r in records})!=len(records):raise AssertionError('Message ID collision')
        status='REAL_MESSAGE_BYTES_CAPTURE_OK'
    finally:
        sys.argv=oldargv;RecoveryNetwork.submit=original
        (dest/'message_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf8')
        by_kind={}
        for r in records:
            g=by_kind.setdefault(r['kind'],dict(messages=0,application_bytes=0));g['messages']+=1;g['application_bytes']+=r['application_bytes']
        summary=dict(schema='real-message-bytes-capture-v1',status=status,messages=len(records),by_kind=by_kind,
            accepted_result_sha256=hashlib.sha256(accepted_path.read_bytes()).hexdigest(),
            message_manifest_sha256=hashlib.sha256((dest/'message_manifest.jsonl').read_bytes()).hexdigest(),
            arguments_replayed=args,scope='Actual bytes submitted by existing real-model B11 clean flow, including controls/features/ACKs. Observer only; original logical service, localhost UDP and received-input model path unchanged. Original clean arguments and model evidence required. Source wall-time overhead not a deployment compute measurement. No channel injection, new AP sensitivity or full-vs-delta comparison; byte evidence for next offline transport replay. Failed runs remain incomplete.')
        (dest/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(status,'messages:',len(records),'result:',dest/'result.json')

if __name__=='__main__':main()
