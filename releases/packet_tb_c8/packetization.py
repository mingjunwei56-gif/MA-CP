"""Single-datagram, single-SDU conditional NR sidelink packing reference.
Selected profile: IPv4(no options)/UDP, unicast PDCP12(no integrity/cipher),
RLC UM12, one RLC PDU per SL MAC TB. Not a complete radio protocol stack.
"""
import struct


def checksum(data):
    data+=b'\0'*(len(data)%2)
    value=sum(struct.unpack('!%dH'%(len(data)//2),data))
    while value>>16:value=(value&65535)+(value>>16)
    return (~value)&65535


def network_packet(payload):
    if not isinstance(payload,bytes) or not 0<len(payload)<=65499:raise ValueError('Bounded nonempty UDP payload bytes')
    udp=struct.pack('!4H',12000,12001,8+len(payload),0)+payload
    # Test addresses/ports only. Zero UDP checksum allowed for IPv4, not IPv6.
    ip=struct.pack('!BBHHHBBH4s4s',0x45,0,20+len(udp),0,0x4000,64,17,0,b'\x0a\0\0\x01',b'\x0a\0\0\x02')
    ip=ip[:10]+struct.pack('!H',checksum(ip))+ip[12:]
    return ip+udp


def mac_wrap(rlc,tbs):
    sub=bytes([4])+bytes([len(rlc)]) if len(rlc)<=255 else bytes([0x44])+struct.pack('!H',len(rlc))
    pdu=b'\x10\0\x01\0'+sub+rlc # V1, fixture upper L2 IDs; LCID4
    padding=tbs-len(pdu)
    if padding<0:raise ValueError('MAC PDU exceeds TBS')
    return pdu+(b'\x3f'+bytes(padding-1) if padding else b''),len(sub),padding


def max_rlc(tbs):
    return max((n for n in (min(255,tbs-6),tbs-7) if n>0 and 4+(2 if n<=255 else 3)+n<=tbs),default=0)


def pack(payload,tbs,*,sn=0):
    if not isinstance(tbs,int) or tbs<12 or not 0<=sn<4096:raise ValueError('Invalid TBS/SN')
    ip=network_packet(payload)
    pdcp=b'\x80\0\0\0'+ip # test PDCP SN0,KNRP-sess0,IP type; not session provisioning
    if len(pdcp)>65535:raise ValueError('Single RLC SDU exceeds reference bound')
    limit=max_rlc(tbs);offset=0;blocks=[]
    whole=len(pdcp)+1<=limit
    while offset<len(pdcp):
        header_bytes=1 if whole else 2 if offset==0 else 4
        count=min(limit-header_bytes,len(pdcp)-offset)
        if count<=0:raise ValueError('No segment capacity')
        last=offset+count==len(pdcp)
        si=0 if whole else 1 if offset==0 else 2 if last else 3
        header=b'\0' if whole else bytes([(si<<6)|(sn>>8),sn&255])+(struct.pack('!H',offset) if offset else b'')
        wire,sub,padding=mac_wrap(header+pdcp[offset:offset+count],tbs)
        blocks.append(dict(wire=wire,offset=offset,si=si,segment_data_bytes=count,rlc_header_bytes=header_bytes,
            sl_mac_header_bytes=4,mac_sdu_subheader_bytes=sub,padding_bytes=padding))
        offset+=count
    return blocks


def unpack(blocks,*,sn=0):
    chunks={};end=None
    for wire in blocks:
        if len(wire)<7 or wire[:4]!=b'\x10\0\x01\0' or wire[4]&0x3f!=4:raise ValueError('Unsupported MAC header')
        wide=bool(wire[4]&0x40);start=7 if wide else 6
        size=int.from_bytes(wire[5:start],'big');rlc=wire[start:start+size]
        if len(rlc)!=size or not rlc:raise ValueError('Truncated RLC PDU')
        pad=wire[start+size:]
        if pad and (pad[0]!=63 or any(pad[1:])):raise ValueError('Invalid padding')
        si=rlc[0]>>6
        if si==0:
            if rlc[0]!=0:raise ValueError('Invalid unsegmented header')
            offset=0;data=rlc[1:];last=True
        else:
            length=2 if si==1 else 4
            if len(rlc)<=length or rlc[0]&0x30 or ((rlc[0]&15)<<8|rlc[1])!=sn:raise ValueError('RLC route/SN/header mismatch')
            offset=0 if si==1 else int.from_bytes(rlc[2:4],'big');data=rlc[length:];last=si==2
        if offset in chunks and chunks[offset]!=data:raise ValueError('Conflicting duplicate')
        chunks[offset]=data
        if last:
            if end is not None and end!=offset+len(data):raise ValueError('Conflicting last segment')
            end=offset+len(data)
    if end is None:return None
    cursor=0;result=bytearray()
    for offset,data in sorted(chunks.items()):
        if offset>cursor:return None
        if offset<cursor:raise ValueError('Overlapping segment')
        result.extend(data);cursor+=len(data)
    if cursor!=end:return None
    if bytes(result[:4])!=b'\x80\0\0\0':raise ValueError('Unsupported PDCP fixture header')
    ip=bytes(result[4:])
    if len(ip)<28 or ip[0]!=0x45 or ip[9]!=17 or checksum(ip[:20])!=0 or int.from_bytes(ip[2:4],'big')!=len(ip):raise ValueError('Invalid IPv4 packet')
    if int.from_bytes(ip[24:26],'big')!=len(ip)-20:raise ValueError('Invalid UDP length')
    return ip[28:]
