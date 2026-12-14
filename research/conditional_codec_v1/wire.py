"""New experimental application format, not a wireless protocol standard."""
import struct
import zlib
import numpy as np
import torch

HEADER=struct.Struct('<4sBBBB6I')  #32B: magic/version/kind/ndim/dtype/shape[4]/scale/crc
KINDS={'feature':1,'summary':2,'pose':3,'padding':4}


def pack(array,kind,scale=0):
    a=np.ascontiguousarray(array)
    if not 1<=a.ndim<=4 or any(x<1 for x in a.shape):raise ValueError('Shape')
    dtype={np.dtype('uint8'):1,np.dtype('<f4'):2}.get(a.dtype)
    if dtype is None:raise ValueError('Only uint8 and little-endian float32 supported')
    shape=tuple(a.shape)+(1,)*(4-a.ndim);body=a.tobytes()
    return HEADER.pack(b'TC01',1,KINDS[kind],a.ndim,dtype,*shape,scale,zlib.crc32(body))+body


def unpack(message,kind,scale=0):
    if len(message)<HEADER.size:raise ValueError('Truncated')
    magic,ver,k,ndim,dtype,*tail=HEADER.unpack_from(message)
    shape=tail[:4];actual_scale,crc=tail[4:]
    if magic!=b'TC01' or ver!=1 or k!=KINDS[kind] or actual_scale!=scale or not 1<=ndim<=4 or dtype not in (1,2):raise ValueError('Header')
    if any(x<1 for x in shape) or any(x!=1 for x in shape[ndim:]):raise ValueError('Shape')
    dt=np.dtype('u1' if dtype==1 else '<f4');body=message[HEADER.size:]
    if len(body)!=int(np.prod(shape))*dt.itemsize or zlib.crc32(body)!=crc:raise ValueError('Length/CRC')
    return np.frombuffer(body,dtype=dt).reshape(tuple(shape[:ndim])).copy()


def quantized_roundtrip(x,kind,scale,training):
    """Forward uses real uint8 bytes. Backward STE is explicit identity wrt x.

    x is already bounded by tanh. CPU byte conversion has NO autograd path.
    """
    if not torch.isfinite(x).all():raise ValueError('Nonfinite features')
    if x.detach().abs().max()>1.000001:raise ValueError('Quantizer range')
    codes=torch.round((x.detach()+1)*127.5).clamp(0,255).to(torch.uint8)
    message=pack(codes.cpu().numpy(),kind,scale)
    restored=unpack(message,kind,scale)
    decoded=torch.from_numpy(restored).to(device=x.device,dtype=x.dtype)/127.5-1
    value=decoded+(x-x.detach()) if training else decoded
    return value,message


class CommunicationAccounting:
    def __init__(self,budget):self.budget=int(budget);self.messages=[]
    def add(self,kind,message):self.messages.append((kind,bytes(message)))
    def finish(self):
        actual=sum(len(x) for _,x in self.messages)
        if actual>self.budget:raise ValueError(f'Budget exceeded: {actual}>{self.budget}; change declared config, not silent pruning')
        # Explicit application frame padding, NOT radio padding. Logical budget
        # need not correspond to a particular packet or standard MAC TBS.
        padding=self.budget-actual
        self.padding=bytes(padding)
        by_kind={}
        for k,v in self.messages:by_kind[k]=by_kind.get(k,0)+len(v)
        return dict(message_bytes=actual,application_padding_bytes=padding,
                    transmitted_application_bytes=actual+len(self.padding),by_kind=by_kind,
                    messages=len(self.messages),headers_bytes=len(self.messages)*HEADER.size,
                    scope='Actual TC01 payloads+32B envelopes+explicit application padding. No PHY/IP/UDP, ACK, late boxes, sparse indices or radio resource claims.')
