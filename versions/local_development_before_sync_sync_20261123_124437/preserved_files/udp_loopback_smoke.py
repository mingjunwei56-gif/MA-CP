"""Real localhost UDP data/ACK, explicit test settings, no radio/AP claims."""
import argparse
import json
import socket
import threading
import time
import numpy as np
from reliable_incremental import Sender,ReceiverEndpoint
from udp_fragments import fragment,Reassembler


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datagram-bytes',type=int,required=True)
    p.add_argument('--retry-timeout-ms',type=float,required=True)
    p.add_argument('--drop-first-ack',action='store_true')
    opt=p.parse_args()
    fragment(b'test',0,opt.datagram_bytes)
    timeout=opt.retry_timeout_ms/1000
    sender=Sender(('udp-smoke','sender','receiver',0),timeout)
    stop=threading.Event();errors=[];received=[]
    stats=dict(data_datagrams=0,data_udp_payload_bytes=0,ack_datagrams=0,
               ack_udp_payload_bytes=0,ack_drops=0)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
        rx.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
        rx.bind(('127.0.0.1',0));tx.bind(('127.0.0.1',0))
        rx.settimeout(.05);tx.settimeout(.01)
        def serve():
            endpoint=ReceiverEndpoint(sender.key);assembly=Reassembler(max(1.,2*timeout))
            try:
                while not stop.is_set():
                    try:packet,peer=rx.recvfrom(65535)
                    except socket.timeout:continue
                    message=assembly.receive(packet,time.monotonic())
                    if message is None:continue
                    out,ack=endpoint.receive(message)
                    if out is not None:received.append(out.copy())
                    if opt.drop_first_ack and not stats['ack_drops']:
                        stats['ack_drops']+=1;continue
                    rx.sendto(ack,peer);stats['ack_datagrams']+=1
                    stats['ack_udp_payload_bytes']+=len(ack)
            except Exception as error:errors.append(repr(error))
        thread=threading.Thread(target=serve);thread.start()
        snapshots=[];a=np.ones((4,96,352),dtype=np.float16)
        attempt=0;start=time.monotonic()
        try:
            for i in range(3):
                a=a.copy();a[:,i,i]=i+2;snapshots.append(a.copy());sender.prepare(a)
                deadline=time.monotonic()+max(5.,10*timeout)
                while sender.pending is not None:
                    if errors:raise RuntimeError(errors)
                    if time.monotonic()>deadline:raise TimeoutError('Smoke test safety deadline')
                    message=sender.poll(time.monotonic())
                    if message is not None:
                        packets=fragment(message,attempt,opt.datagram_bytes);attempt+=1
                        for j,packet in enumerate(packets):
                            tx.sendto(packet,rx.getsockname())
                            stats['data_datagrams']+=1;stats['data_udp_payload_bytes']+=len(packet)
                            if j%32==31:time.sleep(.001)  # Test pacing, not a link-rate model.
                    try:ack,peer=tx.recvfrom(65535)
                    except socket.timeout:continue
                    if peer==rx.getsockname():sender.feedback(ack)
        finally:
            stop.set();thread.join(timeout=2)
        if errors:raise RuntimeError(errors)
        assert not thread.is_alive()
        assert len(received)==len(snapshots)==3
        assert all(a.tobytes()==b.tobytes() for a,b in zip(received,snapshots))
        stats.update(status='UDP_LOOPBACK_OK',verified_snapshots=3,
                     retransmissions=sender.retransmissions,
                     elapsed_wall_s=time.monotonic()-start,
                     datagram_bytes=opt.datagram_bytes,retry_timeout_ms=opt.retry_timeout_ms,
                     scope='Localhost UDP only. Synthetic features. Whole-message retry, no selective fragment ACK. Dropped ACK suppressed before socket send; no wire bytes charged for suppressed ACK. Counts exclude UDP/IP/link headers. No radio capacity or detection AP claim.')
        print(json.dumps(stats,indent=2))


if __name__=='__main__':main()
