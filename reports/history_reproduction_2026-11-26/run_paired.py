"""Fresh 10/full x sync/delay1, frozen artifacts, compare exact shared-prefix inputs/outputs."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',required=True,type=Path)
    p.add_argument('--model-dir',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    manifest=json.loads((HERE/'release_sha256.json').read_text())
    assert all(sha(HERE/name)==digest for name,digest in manifest.items()),'Uploaded bundle differs'
    a.upstream=a.upstream.resolve();a.model_dir=a.model_dir.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    checkpoint=a.model_dir/'net_epoch26.pth'
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    files=sorted((a.upstream/'opencood').rglob('*.py'))+sorted(a.model_dir.glob('*.yaml'))+[checkpoint]
    files+=list(HERE.glob('*.py'))
    before={str(x):sha(x) for x in files}
    (out/'frozen_inputs.json').write_text(json.dumps(before,indent=2))
    env=dict(os.environ,PYTHONHASHSEED='303')
    summaries={}
    for delay in (0,1):
        for frames in (10,0):
            name=f'delay{delay}_'+('10' if frames else 'full');dest=out/name
            command=[sys.executable,str(HERE/'capture_run.py'),'--upstream',str(a.upstream),'--run',str(dest),
                '--upstream-root',str(a.upstream),'--model_dir',str(a.model_dir),'--epoch','26',
                '--mode','collaborative','--history-delay-frames',str(delay),'--frames',str(frames),
                '--save-frame-diagnostics','--output-dir',str(dest)]
            print('Running',name,flush=True)
            with (out/(name+'.log')).open('w') as log:
                subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            summaries[name]=json.loads((dest/'result.json').read_text())
            print(name,'AP70:',summaries[name]['ap70'],flush=True)
    assert before=={str(x):sha(x) for x in files},'Source/config/checkpoint changed during suite'
    comparisons={}
    for delay in (0,1):
        small=out/f'delay{delay}_10';large=out/f'delay{delay}_full'
        hs=json.loads((small/'input_sha256.json').read_text());hl=json.loads((large/'input_sha256.json').read_text())
        assert len(hs)==10 and len(hl)==2170
        inputs_equal=hs==hl[:10];maxdiff=0.;outputs_equal=True
        for i in range(10):
            with np.load(small/'predictions'/f'{i:06d}.npz') as x,np.load(large/'predictions'/f'{i:06d}.npz') as y:
                for key in ('pred_boxes','pred_scores','gt_boxes'):
                    equal=x[key].shape==y[key].shape and np.array_equal(x[key],y[key]);outputs_equal &= equal
                    if x[key].shape==y[key].shape and x[key].size:maxdiff=max(maxdiff,float(np.max(np.abs(x[key]-y[key]))))
        comparisons[str(delay)]=dict(prefix_inputs_bitwise_equal=inputs_equal,prefix_outputs_bitwise_equal=outputs_equal,
                                    prefix_max_difference=maxdiff)
        assert inputs_equal and outputs_equal,comparisons[str(delay)]
    gt_equal=True
    for i in range(2170):
        with np.load(out/'delay0_full/predictions'/f'{i:06d}.npz') as x,np.load(out/'delay1_full/predictions'/f'{i:06d}.npz') as y:
            gt_equal &= np.array_equal(x['gt_boxes'],y['gt_boxes'])
    assert gt_equal,'Sync/delay full GT arrays differ'
    (out/'suite_result.json').write_text(json.dumps(dict(status='PAIRED_HISTORY_PREFIX_VERIFIED',full_gt_equal=gt_equal,
        comparisons=comparisons,runs=summaries,scope='Fresh inference under one frozen suite; historical runs retain separate provenance.'),indent=2))
    print('PAIRED_HISTORY_PREFIX_VERIFIED',out/'suite_result.json')

if __name__=='__main__':main()
