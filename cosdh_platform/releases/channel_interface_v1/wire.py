"""Versioned application envelope. Numeric arrays only, no pickle/compression.

CRC detects accidental corruption, not malicious tampering. Frame-index clock is
explicit; this layer does not assign physical timestamps or radio conditions.
"""
import json
import math
import struct
import zlib
import numpy as np

HEADER=struct.Struct('!4sIII')
MAX_BODY=64*1024*1024
ALLOWED={'|u1','|b1','<f2','<f4','<f8','<i4','<i8'}


def encode(meta,arrays):
    chunks=[];descriptors=[];offset=0
    for name,value in sorted(arrays.items()):
        a=np.asarray(value)
        dtype=a.dtype.newbyteorder('<')
        if dtype.str not in ALLOWED:raise ValueError('Unsupported numeric dtype')
        a=np.ascontiguousarray(a,dtype=dtype)
        if a.dtype.kind=='f' and not np.isfinite(a).all():raise ValueError('Nonfinite payload')
        data=a.tobytes();chunks.append(data)
        descriptors.append(dict(name=name,dtype=dtype.str,shape=list(a.shape),offset=offset,bytes=len(data)))
        offset+=len(data)
    document=dict(protocol='CIF1',metadata=meta,arrays=descriptors)
    header=json.dumps(document,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')
    body=b''.join(chunks)
    if len(header)>65536 or len(body)>MAX_BODY:raise ValueError('Envelope bound exceeded')
    return HEADER.pack(b'CIF1',len(header),len(body),zlib.crc32(header+body))+header+body


def decode(message):
    if len(message)<HEADER.size:raise ValueError('Truncated envelope')
    magic,hsize,bsize,crc=HEADER.unpack_from(message)
    if magic!=b'CIF1' or hsize>65536 or bsize>MAX_BODY or len(message)!=HEADER.size+hsize+bsize:
        raise ValueError('Invalid envelope lengths')
    payload=message[HEADER.size:]
    if zlib.crc32(payload)!=crc:raise ValueError('Envelope checksum mismatch')
    document=json.loads(payload[:hsize]);body=payload[hsize:]
    if document.get('protocol')!='CIF1':raise ValueError('Unknown protocol')
    arrays={};offset=0
    for item in document['arrays']:
        name=item['name'];shape=item['shape'];dtype=item['dtype']
        if name in arrays or dtype not in ALLOWED or any(type(n) is not int or n<0 for n in shape):
            raise ValueError('Invalid array descriptor')
        size=math.prod(shape)*np.dtype(dtype).itemsize
        if item['offset']!=offset or item['bytes']!=size or offset+size>len(body):raise ValueError('Array bounds')
        a=np.frombuffer(body,dtype=dtype,count=math.prod(shape),offset=offset).reshape(shape).copy()
        if a.dtype.kind=='f' and not np.isfinite(a).all():raise ValueError('Nonfinite reconstructed array')
        arrays[name]=a;offset+=size
    if offset!=len(body):raise ValueError('Unclaimed bytes')
    return document['metadata'],arrays


class Ledger:
    def __init__(self):self.frame=None;self.scene=None;self.events=[];self.next_id=0

    def begin(self,frame,scene):self.frame=frame;self.scene=scene

    def exchange(self,kind,sender,receiver,arrays,**extra):
        metadata=dict(kind=kind,sender=str(sender),receiver=str(receiver),frame=self.frame,
                      scene=self.scene,clock_domain='dataset_frame_index',message_id=self.next_id,**extra)
        self.next_id+=1
        message=encode(metadata,arrays);restored_meta,restored=decode(message)
        if restored_meta!=metadata:raise AssertionError('Metadata changed')
        for key,a in arrays.items():
            if np.ascontiguousarray(a).tobytes()!=restored[key].tobytes():raise AssertionError('Array bits changed')
        self.events.append(dict(**metadata,application_bytes=len(message),
                                payload_bytes=sum(a.nbytes for a in restored.values()),
                                message_crc32=zlib.crc32(message),verified=True))
        return restored

    def summary(self):
        totals={}
        for event in self.events:
            item=totals.setdefault(event['kind'],dict(messages=0,application_bytes=0,payload_bytes=0))
            item['messages']+=1;item['application_bytes']+=event['application_bytes'];item['payload_bytes']+=event['payload_bytes']
        return dict(messages=len(self.events),application_bytes=sum(e['application_bytes'] for e in self.events),
                    by_kind=totals,verified_messages=sum(e['verified'] for e in self.events))
