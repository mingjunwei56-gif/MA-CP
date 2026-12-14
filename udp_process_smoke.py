"""Two OS processes, localhost UDP only. Receiver never loads source snapshots.

Optional input: N x C x H x W finite FP16-compatible .npy, sender side only.
Default synthetic snapshots are explicitly labeled, not CoSDH inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np
from incremental_codec import canonical
from reliable_incremental import Sender,ReceiverEndpoint
from udp_fragments import fragment,Reassembler

KEY=('process-smoke','sender','receiver',0)


def receiver(opt):
    endpoint=ReceiverEndpoint(KEY);assembly=Reassembler(2.)
    hashes=[];dropped=0;peer_lock=None;ack_bytes=0;duplicates=0
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
        sock.bind(('127.0.0.1',0));sock.settimeout(.1)
        Path(opt.ready).write_text(json.dumps(dict(port=sock.getsockname()[1],pid=os.getpid())))
        deadline=time.monotonic()+30
        while True:
            if time.monotonic()>deadline:raise TimeoutError('Receiver safety deadline')
            try:packet,peer=sock.recvfrom(65535)
            except socket.timeout:continue
            if peer_lock is None:peer_lock=peer
            if peer!=peer_lock:continue
            if packet==b'PROCESS_SMOKE_DONE':break  # Test lifecycle, not protocol data.
            message=assembly.receive(packet,time.monotonic())
            if message is None:continue
            restored,ack=endpoint.receive(message)
            if restored is not None:hashes.append(hashlib.sha256(restored.tobytes()).hexdigest())
            else:duplicates+=1
            if opt.drop_first_ack and not dropped:dropped=1;continue
            sock.sendto(ack,peer);ack_bytes+=len(ack)
    Path(opt.result).write_text(json.dumps(dict(receiver_pid=os.getpid(),hashes=hashes,
        ack_suppressed=dropped,ack_payload_bytes=ack_bytes,duplicate_messages=duplicates)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datagram-bytes',type=int,default=1200)
    p.add_argument('--retry-timeout-ms',type=float,default=200)
    p.add_argument('--drop-first-ack',action='store_true')
    p.add_argument('--snapshots-npy',help='Sender-only N x C x H x W snapshots')
    p.add_argument('--receiver-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--ready',help=argparse.SUPPRESS);p.add_argument('--result',help=argparse.SUPPRESS)
    opt=p.parse_args()
    if opt.receiver_worker:return receiver(opt)
    fragment(b'test',0,opt.datagram_bytes)
    sender=Sender(KEY,opt.retry_timeout_ms/1000)
    if opt.snapshots_npy:
        raw=np.load(opt.snapshots_npy,allow_pickle=False)
        if raw.ndim!=4 or not len(raw):raise ValueError('Expected N x C x H x W')
        snapshots=[canonical(a) for a in raw];source='sender-provided snapshots'
    else:
        a=np.ones((4,96,352),dtype=np.float16);snapshots=[]
        for i in range(3):
            a=a.copy();a[:,i,i]=i+2;snapshots.append(a)
        source='synthetic snapshots; no detector inference'
    expected=[hashlib.sha256(a.tobytes()).hexdigest() for a in snapshots]
    with tempfile.TemporaryDirectory(prefix='cosdh_udp_') as temp:
        ready=Path(temp)/'ready.json';result=Path(temp)/'result.json'
        command=[sys.executable,str(Path(__file__).resolve()),'--receiver-worker',
                 '--ready',str(ready),'--result',str(result)]
        if opt.drop_first_ack:command.append('--drop-first-ack')
        worker=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            until=time.monotonic()+10
            while not ready.exists():
                if worker.poll() is not None:raise RuntimeError(worker.communicate()[1].decode())
                if time.monotonic()>until:raise TimeoutError('Receiver startup')
                time.sleep(.01)
            # File may briefly exist before the write completes.
            info=None
            while info is None:
                try:info=json.loads(ready.read_text())
                except json.JSONDecodeError:
                    if time.monotonic()>until:raise
                    time.sleep(.01)
            address=('127.0.0.1',info['port']);attempt=0;data_bytes=0;datagrams=0
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                sock.bind(('127.0.0.1',0));sock.settimeout(.01)
                for a in snapshots:
                    sender.prepare(a);until=time.monotonic()+max(5.,10*sender.timeout)
                    while sender.pending is not None:
                        if time.monotonic()>until:raise TimeoutError('Snapshot delivery failed')
                        if worker.poll() is not None:raise RuntimeError('Receiver exited')
                        message=sender.poll(time.monotonic())
                        if message is not None:
                            for i,packet in enumerate(fragment(message,attempt,opt.datagram_bytes)):
                                sock.sendto(packet,address);data_bytes+=len(packet);datagrams+=1
                                if i%32==31:time.sleep(.001)
                            attempt+=1
                        try:ack,peer=sock.recvfrom(65535)
                        except socket.timeout:continue
                        if peer==address:sender.feedback(ack)
                # Local test teardown only; not part of measured transport bytes.
                sock.sendto(b'PROCESS_SMOKE_DONE',address)
            stdout,stderr=worker.communicate(timeout=5)
            if worker.returncode:raise RuntimeError(stderr.decode())
            report=json.loads(result.read_text())
            assert report['receiver_pid']!=os.getpid()
            assert report.pop('hashes')==expected,'Receiver reconstruction differs'
            report.update(status='UDP_TWO_PROCESS_OK',sender_pid=os.getpid(),
                          verified_snapshots=len(expected),source=source,
                          data_datagrams=datagrams,data_udp_payload_bytes=data_bytes,
                          retransmissions=sender.retransmissions,
                          datagram_bytes=opt.datagram_bytes,retry_timeout_ms=opt.retry_timeout_ms,
                          scope='Separate processes with independent caches; feature/ACK exchange via localhost UDP. Result hashes read only after transfer. No shared feature arrays, GPU, AP or radio model. Test settings, not deployment recommendations. UDP/IP headers and test lifecycle signalling excluded.')
            print(json.dumps(report,indent=2))
        finally:
            if worker.poll() is None:
                worker.terminate();worker.communicate(timeout=5)


if __name__=='__main__':main()
