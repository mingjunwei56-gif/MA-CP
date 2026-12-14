"""Instrument a frozen evaluator externally; preserve model/dataset behavior."""
import argparse,hashlib,json,runpy,sys
from pathlib import Path
import numpy as np


def digest_batch(value,h):
    import torch
    if torch.is_tensor(value):value=value.detach().cpu().contiguous().numpy()
    if isinstance(value,np.ndarray):
        h.update(str((value.dtype.str,value.shape)).encode());h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value,dict):
        h.update(b'dict')
        for k,v in value.items():h.update(str(k).encode());digest_batch(v,h)
    elif isinstance(value,(tuple,list)):
        h.update(str((type(value).__name__,len(value))).encode())
        for x in value:digest_batch(x,h)
    elif value is None or isinstance(value,(str,int,float,bool,np.generic)):
        h.update(str((type(value).__name__,value)).encode())
    else:raise TypeError(type(value))


def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',required=True);p.add_argument('--run',required=True)
    a,rest=p.parse_known_args();out=Path(a.run);sys.path.insert(0,a.upstream)
    import torch
    from opencood.tools import train_utils
    original=train_utils.to_device;hashes=[];depth=0
    def tracked(value,*args,**kwargs):
        nonlocal depth
        if depth==0:
            h=hashlib.sha256();digest_batch(value,h);hashes.append(h.hexdigest())
        depth+=1
        try:return original(value,*args,**kwargs)
        finally:depth-=1
    train_utils.to_device=tracked
    sys.argv=['evaluate_frozen.py']+rest
    runpy.run_path(str(Path(__file__).with_name('evaluate_frozen.py')),run_name='__main__')
    (out/'input_sha256.json').write_text(json.dumps(hashes,indent=2))
    (out/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),cudnn=torch.backends.cudnn.version(),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
        seed=303,batch_size=1,num_workers=0),indent=2))


if __name__=='__main__':main()
