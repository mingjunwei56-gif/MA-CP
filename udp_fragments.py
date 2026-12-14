"""Bounded single-message reassembly per peer; no IP/UDP overhead accounting."""
import struct
import zlib

HEADER=struct.Struct('!4sQIIII')  # magic, attempt ID, index, count, total bytes, CRC
MAX_MESSAGE=16*1024*1024


def fragment(message,attempt,datagram_bytes):
    if not HEADER.size<datagram_bytes<=65507:raise ValueError('Invalid datagram size')
    if not 0<len(message)<=MAX_MESSAGE:raise ValueError('Message size limit')
    chunk=datagram_bytes-HEADER.size;count=(len(message)+chunk-1)//chunk
    crc=zlib.crc32(message)
    return [HEADER.pack(b'UF01',attempt,i,count,len(message),crc)+message[i*chunk:(i+1)*chunk]
            for i in range(count)]


class Reassembler:
    def __init__(self,expiry_s):
        if expiry_s<=0:raise ValueError('Positive expiry required')
        self.expiry=expiry_s;self.active=None;self.latest=-1

    def receive(self,packet,now):
        if len(packet)<=HEADER.size:raise ValueError('Truncated fragment')
        magic,attempt,index,count,total,crc=HEADER.unpack_from(packet)
        body=packet[HEADER.size:]
        if magic!=b'UF01' or not 0<count<=65536 or index>=count or not 0<total<=MAX_MESSAGE:
            raise ValueError('Invalid fragment header')
        if attempt<self.latest:return None
        if attempt>self.latest:
            self.latest=attempt;self.active=None
        if self.active is not None and now-self.active[0]>self.expiry:self.active=None
        if self.active is None:self.active=(now,(attempt,count,total,crc),{})
        start,identity,parts=self.active
        if identity!=(attempt,count,total,crc):raise ValueError('Conflicting fragment metadata')
        if index in parts and parts[index]!=body:raise ValueError('Conflicting duplicate fragment')
        parts[index]=body
        if sum(map(len,parts.values()))>total:raise ValueError('Reassembly size exceeded')
        if len(parts)!=count:return None
        message=b''.join(parts[i] for i in range(count));self.active=None
        if len(message)!=total or zlib.crc32(message)!=crc:raise ValueError('Message integrity failure')
        return message
