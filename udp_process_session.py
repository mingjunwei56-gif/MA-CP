"""UDP receiver/cache in spawned process; verified output handed to model via IPC.

IPC carries route setup and receiver application output, never sender features.
Blocking correctness test; not a deadline/radio model or split detector deployment.
"""
import multiprocessing as mp
import os
import socket
import time
from incremental_codec import canonical,encode
from reliable_incremental import Sender,ReceiverEndpoint
from udp_fragments import fragment,Reassembler


def receiver_worker(pipe):
    endpoints={}
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
        sock.bind(('127.0.0.1',0));sock.settimeout(.02)
        pipe.send((sock.getsockname()[1],os.getpid()))
        while True:
            command=pipe.recv()
            if command[0]=='close':return
            _,key,peer,drop,timeout=command
            endpoint=endpoints.setdefault(key,ReceiverEndpoint(key))
            assembly=Reassembler(max(1.,2*timeout));restored=None
            ack_bytes=0;ack_count=0;suppressed=0
            pipe.send('ready');start=time.monotonic()
            while True:
                if pipe.poll():
                    if pipe.recv()!='done':raise ValueError('Unexpected receiver command')
                    if restored is None:raise ValueError('No reconstructed output')
                    pipe.send((restored,ack_bytes,ack_count,suppressed));break
                if time.monotonic()-start>max(10.,20*timeout):raise TimeoutError('Receiver safety limit')
                try:packet,address=sock.recvfrom(65535)
                except socket.timeout:continue
                if address!=peer:continue
                message=assembly.receive(packet,time.monotonic())
                if message is None:continue
                output,ack=endpoint.receive(message)
                if output is not None:
                    if restored is not None:raise ValueError('Duplicate application commit')
                    restored=output
                if drop and suppressed==0:suppressed=1;continue
                sock.sendto(ack,address);ack_bytes+=len(ack);ack_count+=1


class ProcessUdpSession:
    def __init__(self,datagram_bytes,retry_timeout_s,drop_control=None):
        fragment(b'test',0,datagram_bytes)
        self.size=datagram_bytes;self.timeout=retry_timeout_s;self.control=drop_control
        self.senders={};self.closed=False
        context=mp.get_context('spawn');self.pipe,child=context.Pipe()
        self.worker=context.Process(target=receiver_worker,args=(child,))
        self.worker.start();child.close()
        if not self.pipe.poll(15):self.close();raise TimeoutError('Receiver startup')
        self.port,self.pid=self.pipe.recv()
        assert self.pid!=os.getpid()

    def transmit(self,key,array):
        a=canonical(array);sender=self.senders.setdefault(key,Sender(key,self.timeout))
        _,stats=encode(key,a,sender.version,sender.base);sender.prepare(a)
        drop=self.control is not None and not self.control.get('dropped',False)
        retries=sender.retransmissions;attempt=0;sent=0;datagrams=0;wire=0
        start=time.monotonic()
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            sock.bind(('127.0.0.1',0));sock.settimeout(.01)
            self.pipe.send(('begin',key,sock.getsockname(),drop,self.timeout))
            if not self.pipe.poll(5) or self.pipe.recv()!='ready':raise RuntimeError('Receiver not ready')
            while sender.pending is not None:
                if not self.worker.is_alive():raise RuntimeError('Receiver process exited')
                if time.monotonic()-start>max(5.,10*self.timeout):raise TimeoutError('UDP recovery failed; no bypass')
                message=sender.poll(time.monotonic())
                if message is not None:
                    sent+=len(message)
                    for i,packet in enumerate(fragment(message,attempt,self.size)):
                        sock.sendto(packet,('127.0.0.1',self.port));datagrams+=1;wire+=len(packet)
                        if i%32==31:time.sleep(.001)
                    attempt+=1
                try:ack,peer=sock.recvfrom(65535)
                except socket.timeout:continue
                if peer==('127.0.0.1',self.port):sender.feedback(ack)
            self.pipe.send('done')
            if not self.pipe.poll(5):raise TimeoutError('Receiver application handoff')
            restored,ack_bytes,ack_count,suppressed=self.pipe.recv()
        if suppressed:self.control['dropped']=True
        if restored.tobytes()!=a.tobytes():raise AssertionError('Process receiver bits changed')
        stats.update(data_bytes=sent,ack_bytes=ack_bytes,nack_bytes=0,failed_delta_bytes=0,
                     total_application_bytes=sent+ack_bytes,forced_refresh=False,bitwise_equal=True,
                     udp_data_datagrams=datagrams,udp_data_payload_bytes=wire,
                     udp_ack_datagrams=ack_count,udp_ack_payload_bytes=ack_bytes,
                     udp_ack_suppressed=suppressed,udp_retransmissions=sender.retransmissions-retries,
                     udp_blocking_wall_s=time.monotonic()-start,udp_receiver_pid=self.pid)
        return restored,stats

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            if self.worker.is_alive():self.pipe.send(('close',));self.worker.join(2)
        finally:
            if self.worker.is_alive():self.worker.terminate();self.worker.join(2)
            self.pipe.close()
