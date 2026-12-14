"""Actual feature byte delivery over localhost UDP. Blocking correctness audit.

Receiver application handoff uses a queue after verified socket reception.
No bypass to original features on timeout. No physical channel model.
"""
import queue
import socket
import threading
import time
from incremental_codec import canonical,encode
from reliable_incremental import Sender,ReceiverEndpoint
from udp_fragments import fragment,Reassembler


class UdpIncrementalSession:
    def __init__(self,datagram_bytes,retry_timeout_s,drop_control=None):
        fragment(b'test',0,datagram_bytes)
        self.size=datagram_bytes;self.timeout=retry_timeout_s
        self.control=drop_control;self.links={}

    def transmit(self,key,array):
        a=canonical(array)
        if key not in self.links:
            self.links[key]=(Sender(key,self.timeout),ReceiverEndpoint(key))
        sender,receiver=self.links[key]
        _,stats=encode(key,a,sender.version,sender.base)
        sender.prepare(a);outputs=queue.Queue();errors=queue.Queue();stop=threading.Event()
        wire=dict(udp_data_datagrams=0,udp_data_payload_bytes=0,udp_ack_datagrams=0,
                  udp_ack_payload_bytes=0,udp_ack_suppressed=0)
        before_retries=sender.retransmissions
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx,socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
            rx.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
            rx.bind(('127.0.0.1',0));tx.bind(('127.0.0.1',0))
            rx.settimeout(.02);tx.settimeout(.01)
            def serve():
                assembly=Reassembler(max(1.,2*self.timeout))
                try:
                    while not stop.is_set():
                        try:packet,peer=rx.recvfrom(65535)
                        except socket.timeout:continue
                        if peer!=tx.getsockname():continue
                        message=assembly.receive(packet,time.monotonic())
                        if message is None:continue
                        restored,reply=receiver.receive(message)
                        if restored is not None:outputs.put(restored)
                        if self.control is not None and not self.control.get('dropped',False):
                            self.control['dropped']=True;wire['udp_ack_suppressed']+=1;continue
                        rx.sendto(reply,peer)
                        wire['udp_ack_datagrams']+=1;wire['udp_ack_payload_bytes']+=len(reply)
                except Exception as error:errors.put(error)
            thread=threading.Thread(target=serve);thread.start()
            attempt=0;app_sent=0;start=time.monotonic()
            try:
                while sender.pending is not None:
                    if not errors.empty():raise errors.get()
                    if time.monotonic()-start>max(5.,10*self.timeout):
                        raise TimeoutError('UDP recovery safety limit; no feature bypass')
                    message=sender.poll(time.monotonic())
                    if message is not None:
                        app_sent+=len(message)
                        packets=fragment(message,attempt,self.size);attempt+=1
                        for i,packet in enumerate(packets):
                            tx.sendto(packet,rx.getsockname())
                            wire['udp_data_datagrams']+=1;wire['udp_data_payload_bytes']+=len(packet)
                            if i%32==31:time.sleep(.001)
                    try:reply,peer=tx.recvfrom(65535)
                    except socket.timeout:continue
                    if peer==rx.getsockname():sender.feedback(reply)
            finally:
                stop.set();thread.join(timeout=2)
            if thread.is_alive():raise RuntimeError('UDP receiver did not stop')
            if not errors.empty():raise errors.get()
        restored=outputs.get_nowait()
        if not outputs.empty():raise AssertionError('Snapshot applied multiple times')
        if restored.tobytes()!=a.tobytes():raise AssertionError('UDP restored bits differ')
        stats.update(wire,data_bytes=app_sent,ack_bytes=wire['udp_ack_payload_bytes'],
                     nack_bytes=0,failed_delta_bytes=0,forced_refresh=False,bitwise_equal=True,
                     total_application_bytes=app_sent+wire['udp_ack_payload_bytes'],
                     udp_retransmissions=sender.retransmissions-before_retries,
                     udp_blocking_wall_s=time.monotonic()-start)
        return restored,stats
