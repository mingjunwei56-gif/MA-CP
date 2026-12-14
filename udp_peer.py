"""Manually launched UDP peers for trusted-network feature replay.

Single route, session per process run; restart both endpoints together.
Not authenticated/encrypted. No detector or physical channel simulation.
"""
import argparse
import hashlib
import json
import os
import socket
import time
import numpy as np
from incremental_codec import canonical
from reliable_incremental import Sender,ReceiverEndpoint
from udp_fragments import fragment,Reassembler

KEY=('device-replay','sender','receiver',0)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['send','receive'])
    p.add_argument('--host',required=True,help='Destination for send; bind address for receive')
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--peer-ip',help='Receiver accepts data only from this sender IP')
    p.add_argument('--snapshots-npy')
    p.add_argument('--frames',type=int,default=10)
    p.add_argument('--datagram-bytes',type=int,default=1200)
    p.add_argument('--retry-timeout-ms',type=float,default=200)
    p.add_argument('--drop-first-ack',action='store_true')
    p.add_argument('--idle-timeout-s',type=float,default=30)
    p.add_argument('--completion-grace-s',type=float,default=3)
    opt=p.parse_args()
    if not 0<opt.port<65536 or opt.frames<=0:raise ValueError('Invalid port/frame count')
    if not opt.idle_timeout_s>0 or not opt.completion_grace_s>0:raise ValueError('Positive time limits required')
    report=dict(role=opt.role,pid=os.getpid())
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        sock.settimeout(.02)
        if opt.role=='receive':
            if not opt.peer_ip:raise ValueError('Receiver requires explicit --peer-ip')
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
            sock.bind((opt.host,opt.port))
            endpoint=ReceiverEndpoint(KEY);assembly=Reassembler(opt.idle_timeout_s)
            hashes=[];suppressed=0;ack_bytes=0;peer_lock=None;completed=None
            last=time.monotonic()
            print('UDP_RECEIVER_READY',flush=True)
            while True:
                now=time.monotonic()
                if completed is not None and now-completed>=opt.completion_grace_s:break
                if now-last>opt.idle_timeout_s:raise TimeoutError('No complete session; check addresses/UDP reachability')
                try:packet,peer=sock.recvfrom(65535)
                except socket.timeout:continue
                if peer[0]!=opt.peer_ip or (peer_lock is not None and peer!=peer_lock):continue
                if peer_lock is None:peer_lock=peer
                last=time.monotonic();message=assembly.receive(packet,last)
                if message is None:continue
                restored,ack=endpoint.receive(message)
                if restored is not None:
                    hashes.append(hashlib.sha256(restored.tobytes()).hexdigest())
                    if len(hashes)>opt.frames:raise ValueError('More snapshots than expected')
                if opt.drop_first_ack and suppressed==0:suppressed=1;continue
                sock.sendto(ack,peer);ack_bytes+=len(ack)
                if len(hashes)==opt.frames and completed is None:completed=time.monotonic()
            report.update(status='UDP_PEER_RECEIVE_OK',received_snapshots=len(hashes),
                          sha256=hashes,ack_suppressed=suppressed,ack_payload_bytes=ack_bytes)
        else:
            if not opt.snapshots_npy:raise ValueError('Sender requires snapshots')
            raw=np.load(opt.snapshots_npy,allow_pickle=False)
            if raw.ndim!=4 or len(raw)<opt.frames:raise ValueError('Insufficient N x C x H x W snapshots')
            sender=Sender(KEY,opt.retry_timeout_ms/1000)
            address=(socket.gethostbyname(opt.host),opt.port)
            hashes=[];durations=[];attempt=0;datagrams=0;wire_bytes=0
            fragment(b'test',0,opt.datagram_bytes)
            for a in raw[:opt.frames]:
                a=canonical(a);hashes.append(hashlib.sha256(a.tobytes()).hexdigest())
                sender.prepare(a);start=time.monotonic()
                while sender.pending is not None:
                    if time.monotonic()-start>opt.idle_timeout_s:raise TimeoutError('ACK timeout; no feature bypass')
                    message=sender.poll(time.monotonic())
                    if message is not None:
                        for i,packet in enumerate(fragment(message,attempt,opt.datagram_bytes)):
                            sock.sendto(packet,address);datagrams+=1;wire_bytes+=len(packet)
                            if i%32==31:time.sleep(.001)
                        attempt+=1
                    try:ack,peer=sock.recvfrom(65535)
                    except socket.timeout:continue
                    if peer==address:sender.feedback(ack)
                durations.append(1000*(time.monotonic()-start))
            report.update(status='UDP_PEER_SEND_OK',acked_snapshots=len(hashes),sha256=hashes,
                          application_completion_ms=durations,retransmissions=sender.retransmissions,
                          data_datagrams=datagrams,data_udp_payload_bytes=wire_bytes)
    report['scope']='Actual UDP peer replay; compare ordered SHA256 arrays on both sides. Completion includes encode/send pacing/reassembly/ACK/retries, not one-way radio latency. Test configuration, not standard-derived. No GPU or AP. UDP/IP/link headers excluded.'
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
