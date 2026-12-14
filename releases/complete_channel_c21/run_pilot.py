"""Two bounded ten-frame channel receipt pilots, full logs on disk."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--accepted-clean-result',type=Path,required=True)
    p.add_argument('--delivery-dir',required=True);p.add_argument('--output-root',type=Path,required=True)
    o=p.parse_args();prior=json.loads(o.accepted_clean_result.read_text())
    if prior.get('acceptance_case')!='clean' or prior.get('prediction_verified_frames')!=10 or prior.get('prediction_max_abs_difference')!=0.:raise ValueError('Require accepted B11 exact clean10 result')
    o.output_root.mkdir(parents=True,exist_ok=False);summaries=[]
    for condition in ('LOS','NLOS'):
        name=condition.lower()+'_mcs20';args=dict(prior['arguments']);args['case']='clean'
        args.update(output_dir=str(o.output_root/name),delivery_dir=o.delivery_dir,condition=condition,mcs=20)
        cmd=[sys.executable,str(Path(__file__).with_name('evaluate_complete_channel.py'))]
        for key,value in args.items():
            cmd.extend(['--model_dir' if key=='model_dir' else '--'+key.replace('_','-'),str(value)])
        log=o.output_root/(name+'.log');print('Running:',name,flush=True)
        with log.open('w',encoding='utf8') as f:run=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        if run.returncode:
            print('\n'.join(log.read_text(encoding='utf8',errors='replace').splitlines()[-20:]));raise SystemExit(run.returncode)
        r=json.loads((o.output_root/name/'result.json').read_text())
        summary=dict(condition=condition,mcs=20,frames=r['completed_frames'],ap70=r['ap70'],
            gt_sha256=r['gt_sha256'],prediction_verified=r['prediction_verified_frames'],
            prediction_max_diff=r['prediction_max_abs_difference'],inputs=r['deadline_input_counts'],
            recovery=r['acceptance_checks'],channel_counts=r['network']['channel']['counts'])
        summaries.append(summary)
        print('PASS:',name,'frames:',summary['frames'],'AP70:',round(summary['ap70'],8))
        print('inputs:',summary['inputs'],'prediction_verified:',summary['prediction_verified'])
        print('recovery:',summary['recovery']);print('TB:',summary['channel_counts'],'log:',log)
    (o.output_root/'pilot_result.json').write_text(json.dumps(summaries,indent=2),encoding='utf8')
    print('MODEL_COMPLETE_CHANNEL_PILOT_OK',o.output_root/'pilot_result.json')

if __name__=='__main__':main()
