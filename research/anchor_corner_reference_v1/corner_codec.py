import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from corners import SETTINGS

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'anchor_summary_v1'))
from anchors import _pack,_unpack


def metadata(summary,mode,count):
    settings_sha=hashlib.sha256(json.dumps(SETTINGS,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(summary_sha256=hashlib.sha256(summary).hexdigest(),mode=mode,count=count,xy_step_m=.01,
        representation=SETTINGS['representation'],settings_sha256=settings_sha,anchor_order='original_AS01_supported_order',coordinate_frame='receiver_local')


def encode(summary,xy,valid,mode):
    xy=np.asarray(xy,dtype=float);valid=np.asarray(valid,dtype=bool)
    if mode not in ('support','position') or xy.shape!=(len(valid),2) or len(valid)>128 or not np.isfinite(xy).all():raise ValueError('Invalid corner message')
    payload=valid.astype('u1').tobytes()
    if mode=='position':
        q=np.rint(xy[valid]/.01)
        if np.any(np.abs(q)>1000000):raise ValueError('Corner coordinates outside bounds')
        payload+=q.astype('<i4').tobytes()
    return _pack(b'GC01',metadata(summary,mode,len(valid)),payload)


def decode(blob,summary,mode,count):
    meta,payload=_unpack(blob,b'GC01')
    if meta!=metadata(summary,mode,count) or len(payload)<count:raise ValueError('Corner dependency/spec differs')
    flags=np.frombuffer(payload[:count],dtype='u1')
    if np.any(flags>1):raise ValueError('Invalid corner flags')
    valid=flags.astype(bool);expected=count+(8*int(valid.sum()) if mode=='position' else 0)
    if len(payload)!=expected:raise ValueError('Invalid sparse corner payload')
    xy=np.zeros((count,2))
    if mode=='position':xy[valid]=np.frombuffer(payload[count:],dtype='<i4').reshape(-1,2)*.01
    return xy,valid
