"""Two bounded model acceptance checks, full logs on disk, concise console."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--upstream-root',required=True);p.add_argument('--model_dir',required=True)
    p.add_argument('--reference-result',required=True);p.add_argument('--output-root',required=True)
    args=p.parse_args();out=Path(args.output_root)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    results={}
    for case in ('clean','feature_loss'):
        log=out/(case+'.log');dest=out/case
        cmd=[sys.executable,str(Path(__file__).with_name('evaluate_acceptance.py')),
            '--upstream-root',args.upstream_root,'--model_dir',args.model_dir,
            '--reference-result',args.reference_result,'--epoch','26','--frames','10',
            '--udp-datagram-bytes','1200','--udp-safety-timeout-s','30',
            '--frame-period-ms','100','--deadline-ms','100','--budget-factor','2',
            '--retry-timeout-ms','100','--max-attempts','3','--case',case,'--output-dir',str(dest)]
        print('Running:',case,flush=True)
        with log.open('w',encoding='utf8') as stream:
            run=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        text=log.read_text(encoding='utf8',errors='replace')
        if run.returncode:
            print('FAILED:',case,'log:',log)
            print('\n'.join(text.splitlines()[-25:]));raise SystemExit(run.returncode)
        r=json.loads((dest/'result.json').read_text(encoding='utf8'))
        results[case]={k:r[k] for k in ('acceptance_checks','prediction_verified_frames',
            'prediction_max_abs_difference','ap70','deadline_input_counts','total_udp_payload_bytes')}
        print('PASS:',case,'frames:',r['completed_frames'],'AP70:',round(r['ap70'],8))
        print('prediction verified/max_diff:',r['prediction_verified_frames'],r['prediction_max_abs_difference'])
        print('retries:',r['acceptance_checks']['feature_retries'],'inputs:',r['deadline_input_counts'])
        print('delivered_UDP_bytes:',r['total_udp_payload_bytes'],'erased_logical_bytes:',r['network']['loss_audit']['erased_logical_udp_payload_bytes'])
        print('warnings:',sum('RuntimeWarning:' in line for line in text.splitlines()),'full_log:',log)
    results['accounting_note']='Delivered UDP bytes exclude logically erased attempt; its consumed simulated-service bytes are reported separately in each full result.'
    (out/'suite_result.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print('MODEL_RECOVERY_SUITE_OK',out/'suite_result.json')


if __name__=='__main__':main()
