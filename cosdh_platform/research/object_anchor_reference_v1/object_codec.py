"""Explicit local detection summary, exact FP32 corners and scores."""
import json
import struct
import zlib
import numpy as np

HEADER=struct.Struct('<4sBHI');CRC=struct.Struct('<I');MAX_OBJECTS=4096;MAX_METADATA=4096


def metadata(agent_id,frame_token,checkpoint,count):
    return dict(agent_id=str(agent_id),frame_token=str(frame_token),checkpoint_sha256=str(checkpoint),count=count,
        representation='corners8x3-score-fp32-v1',coordinate_frame='agent_local',localization_covariance='not_provided')


def encode(boxes,scores,*,agent_id,frame_token,checkpoint):
    boxes=np.asarray(boxes,dtype='<f4');scores=np.asarray(scores,dtype='<f4')
    if scores.ndim!=1 or boxes.shape!=(len(scores),8,3) or len(scores)>MAX_OBJECTS or not np.isfinite(boxes).all() or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise ValueError('Invalid finite boxes/scores')
    if len(str(frame_token))!=64 or len(str(checkpoint))!=64:raise ValueError('Bounded frame/checkpoint digest required')
    meta=json.dumps(metadata(agent_id,frame_token,checkpoint,len(scores)),sort_keys=True,separators=(',',':')).encode()
    if len(meta)>MAX_METADATA:raise ValueError('Metadata too large')
    payload=np.concatenate([boxes.reshape(-1,24),scores[:,None]],axis=1).astype('<f4').tobytes()
    body=HEADER.pack(b'OD01',1,len(meta),len(payload))+meta+payload
    return body+CRC.pack(zlib.crc32(body))


def decode(blob,*,agent_id,frame_token,checkpoint):
    if not isinstance(blob,bytes) or len(blob)<HEADER.size+CRC.size or len(blob)>MAX_METADATA+MAX_OBJECTS*100+HEADER.size+CRC.size:raise ValueError('Invalid object message length')
    tag,version,m,p=HEADER.unpack_from(blob)
    if tag!=b'OD01' or version!=1 or m>MAX_METADATA or len(blob)!=HEADER.size+m+p+CRC.size:raise ValueError('Object framing mismatch')
    if CRC.unpack_from(blob,len(blob)-CRC.size)[0]!=zlib.crc32(blob[:-CRC.size]):raise ValueError('Object CRC mismatch')
    meta=json.loads(blob[HEADER.size:HEADER.size+m].decode());n=meta.get('count')
    if type(n)is not int or not 0<=n<=MAX_OBJECTS or meta!=metadata(agent_id,frame_token,checkpoint,n) or p!=n*100:raise ValueError('Object dependency/spec mismatch')
    values=np.frombuffer(blob[HEADER.size+m:-CRC.size],dtype='<f4').reshape(n,25)
    boxes=values[:,:24].reshape(n,8,3).copy();scores=values[:,24].copy()
    if not np.isfinite(values).all() or np.any((scores<0)|(scores>1)):raise ValueError('Invalid decoded prediction')
    return boxes,scores
