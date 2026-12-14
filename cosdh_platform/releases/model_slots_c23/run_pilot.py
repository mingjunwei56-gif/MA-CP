"""One ten-frame LOS/MCS20 resource-clock model integration run."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--accepted-clean-result',type=Path,required=True)
    p.add_argument('--delivery-dir',required=True);p.add_argument('--frozen-profile',required=True)
    p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    prior=json.loads(o.accepted_clean_result.read_text())
    if prior.get('acceptance_case')!='clean' or prior.get('prediction_verified_frames')!=10 or prior.get('prediction_max_abs_difference')!=0.:raise ValueError('Require accepted exact B11 clean10 result')
    o.output_dir.mkdir(parents=True,exist_ok=False)
    args=dict(prior['arguments']);args.update(case='clean',condition='LOS',mcs=20,
        output_dir=str(o.output_dir/'model_run'),delivery_dir=o.delivery_dir,frozen_profile=o.frozen_profile,
        grant_policy=str(Path(__file__).resolve().parents[1]/'resource_clock_c22/grant_policy.json'))
    cmd=[sys.executable,str(Path(__file__).with_name('evaluate_slot_model.py'))]
    for key,value in args.items():cmd.extend(['--model_dir' if key=='model_dir' else '--'+key.replace('_','-'),str(value)])
    log=o.output_dir/'model.log'
    print('Running: LOS MCS20 reserved-slot timing pilot',flush=True)
    with log.open('w',encoding='utf8') as f:run=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    if run.returncode:
        print('\n'.join(log.read_text(encoding='utf8',errors='replace').splitlines()[-22:]));raise SystemExit(run.returncode)
    r=json.loads((o.output_dir/'model_run/result.json').read_text())
    summary=dict(frames=r['completed_frames'],ap70=r['ap70'],gt_sha256=r['gt_sha256'],
        inputs=r['deadline_input_counts'],timing_checks=r['acceptance_checks'],
        slot_ms=r['network']['resource_clock']['slot_ms'],channel_counts=r['network']['channel']['counts'])
    (o.output_dir/'pilot_result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('frames:',summary['frames'],'AP70:',round(summary['ap70'],8),'slot_ms:',summary['slot_ms'])
    print('inputs:',summary['inputs']);print('timing:',summary['timing_checks'])
    print('completed_message_TB_counts:',summary['channel_counts'])
    print('MODEL_SLOT_TIMING_PILOT_OK',o.output_dir/'pilot_result.json','log:',log)

if __name__=='__main__':main()
