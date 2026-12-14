"""Lossless FP16 vector replacement with acknowledged per-directed-link caches.

Whole application messages, reliable synchronous delivery, no MTU/queue/radio.
Full mode sparsely serializes nonzero BIT vectors (including negative zero).
Delta mode includes every changed vector, including transitions to zero.
"""
import json
import struct
import zlib
import numpy as np

HEADER=struct.Struct('<4sBBH4I2Q2I')
ACK=struct.Struct('<4sIQI')
NACK=struct.Struct('<4sIQQ')
NO_BASE=(1<<64)-1


class CacheBaseMismatch(ValueError):
    def __init__(self,reply):
        super().__init__('Cache base mismatch; full refresh required')
        self.reply=reply


def canonical(array):
    a=np.ascontiguousarray(array,dtype='<f2')
    if a.ndim!=3 or any(n<=0 for n in a.shape) or not np.isfinite(a).all():
        raise ValueError('Expected finite nonempty CxHxW FP16 array')
    return a


def checksum(a):
    return zlib.crc32(a.tobytes())


def route_id(key):
    return zlib.crc32(json.dumps(key,ensure_ascii=False,separators=(',',':')).encode())


def vectors(a):
    return np.ascontiguousarray(a.reshape(a.shape[0],-1).T).view('<u2')


def encode(key,array,version,base=None):
    a=canonical(array);current=vectors(a)
    indices=np.flatnonzero(np.any(current!=0,axis=1)).astype('<u4')
    mode=0;base_version=NO_BASE
    if base is not None and base[1].shape==a.shape:
        old_version,old=base
        changed=np.flatnonzero(np.any(current!=vectors(old),axis=1)).astype('<u4')
        if len(changed)<len(indices):
            mode=1;indices=changed;base_version=old_version
    body=indices.tobytes()+current[indices].tobytes()
    header=HEADER.pack(b'CI01',mode,1,HEADER.size,*a.shape,route_id(key),base_version,version,len(indices),checksum(a))
    full_bytes=HEADER.size+np.count_nonzero(np.any(current!=0,axis=1))*(4+2*a.shape[0])
    return header+body,dict(mode='delta' if mode else 'full',positions=len(indices),
                           data_bytes=len(header)+len(body),full_reference_bytes=int(full_bytes),
                           full_tensor_bytes=int(a.nbytes),version=version)


class Receiver:
    def __init__(self):self.cache={}

    def receive(self,key,message):
        if len(message)<HEADER.size:raise ValueError('Truncated header')
        magic,mode,protocol,header,c,h,w,route,base,version,n,crc=HEADER.unpack_from(message)
        if (magic,protocol,header)!=(b'CI01',1,HEADER.size) or mode not in (0,1):
            raise ValueError('Unknown protocol')
        if route!=route_id(key) or min(c,h,w)<=0 or n>h*w:
            raise ValueError('Invalid route/shape/count')
        if len(message)!=HEADER.size+n*(4+2*c):raise ValueError('Invalid message size')
        previous=self.cache.get(key)
        if previous is not None and version<=previous[0]:raise ValueError('Stale/replayed version')
        if mode:
            if previous is None or previous[0]!=base or previous[1].shape!=(c,h,w):
                raise CacheBaseMismatch(NACK.pack(b'CN01',route,base,previous[0] if previous else NO_BASE))
            restored=vectors(previous[1]).copy()
        else:
            if base!=NO_BASE:raise ValueError('Invalid full base')
            restored=np.zeros((h*w,c),dtype='<u2')
        idx=np.frombuffer(message,dtype='<u4',count=n,offset=HEADER.size)
        if n and (idx[-1]>=h*w or np.any(idx[1:]<=idx[:-1])):
            raise ValueError('Invalid or duplicate position indices')
        values=np.frombuffer(message,dtype='<u2',count=n*c,offset=HEADER.size+4*n).reshape(n,c)
        restored[idx]=values
        a=np.ascontiguousarray(restored.view('<f2').T.reshape(c,h,w))
        if not np.isfinite(a).all() or checksum(a)!=crc:
            raise ValueError('Reconstruction checksum mismatch')
        self.cache[key]=(version,a.copy())
        return a,ACK.pack(b'CA01',route,version,crc)


class IncrementalSession:
    """Sender and receiver state are separate; update sender only after valid ACK."""
    def __init__(self):
        self.sender={};self.receiver=Receiver()

    def transmit(self,key,array):
        a=canonical(array);base=self.sender.get(key)
        version=base[0]+1 if base is not None else 0
        message,stats=encode(key,a,version,base)
        refresh=False;failed_bytes=nack_bytes=0
        try:
            restored,ack=self.receiver.receive(key,message)
        except CacheBaseMismatch as error:
            # Explicit receiver NACK; no direct inspection of receiver cache.
            magic,route,requested,_=NACK.unpack(error.reply)
            if (magic,route,requested)!=(b'CN01',route_id(key),base[0]):raise ValueError('Invalid NACK')
            refresh=True;failed_bytes=len(message);nack_bytes=len(error.reply)
            message,stats=encode(key,a,version,None)
            restored,ack=self.receiver.receive(key,message)
        magic,route,v,crc=ACK.unpack(ack)
        if (magic,route,v,crc)!=(b'CA01',route_id(key),version,checksum(a)):
            raise ValueError('Invalid ACK')
        if restored.tobytes()!=a.tobytes():raise AssertionError('Bitwise reconstruction failed')
        self.sender[key]=(version,a.copy())
        stats.update(ack_bytes=len(ack),nack_bytes=nack_bytes,failed_delta_bytes=failed_bytes,
                     total_application_bytes=len(message)+len(ack)+nack_bytes+failed_bytes,
                     forced_refresh=refresh,bitwise_equal=True)
        return restored,stats
