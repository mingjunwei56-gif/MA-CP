"""Bounded lossless CIF1 byte codec; no FP conversion or changed decisions."""
import struct
import zlib
MAX_BYTES=16*1024*1024
HEADER=struct.Struct('!4sB3xIII')

def shuffle4(data):
    padded=data+b'\0'*((-len(data))%4)
    return b''.join(padded[lane::4] for lane in range(4))

def unshuffle4(data,size):
    if len(data)!=((size+3)//4)*4:raise ValueError('Bad shuffled length')
    width=len(data)//4;output=bytearray(len(data))
    for lane in range(4):output[lane::4]=data[lane*width:(lane+1)*width]
    if any(output[size:]):raise ValueError('Nonzero shuffle padding')
    return bytes(output[:size])

def encode(message):
    if not isinstance(message,bytes) or not 4<=len(message)<=MAX_BYTES or message[:4]!=b'CIF1':raise ValueError('Bounded CIF1 bytes required')
    candidates=[('raw',message)]
    for mode,name,data in ((1,'zlib',message),(2,'shuffle4_zlib',shuffle4(message))):
        body=zlib.compress(data,level=6)
        candidates.append((name,HEADER.pack(b'CL25',mode,len(message),len(body),zlib.crc32(message))+body))
    name,wire=min(candidates,key=lambda x:len(x[1]))
    return wire,dict(mode=name,original_bytes=len(message),encoded_bytes=len(wire),candidate_bytes={name:len(data) for name,data in candidates})

def decode(wire):
    if not isinstance(wire,bytes) or len(wire)<4:raise ValueError('Truncated codec input')
    if wire[:4]==b'CIF1':
        if len(wire)>MAX_BYTES:raise ValueError('Raw message too large')
        return wire
    if len(wire)<HEADER.size:raise ValueError('Truncated header')
    magic,mode,size,body_size,crc=HEADER.unpack_from(wire)
    if magic!=b'CL25' or mode not in (1,2) or not 4<=size<=MAX_BYTES or len(wire)!=HEADER.size+body_size:raise ValueError('Invalid codec header')
    expected=size if mode==1 else ((size+3)//4)*4
    d=zlib.decompressobj();data=d.decompress(wire[HEADER.size:],expected+1)
    if len(data)!=expected or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('Invalid/bounded decompression length or stream')
    restored=data if mode==1 else unshuffle4(data,size)
    if restored[:4]!=b'CIF1' or zlib.crc32(restored)!=crc:raise ValueError('Restored message checksum mismatch')
    return restored
