"""Lossless localhost UDP carrier for every declared CIF1 message class.

Logical nodes use distinct persistent sockets in one process. A receiver thread
reassembles bytes; no echo, synthetic loss, rate limiter or transport retry.
Safety timeout aborts rather than bypassing the network. Pacing is test-only.
"""
import queue
import socket
import threading
import time
import zlib
import numpy as np
from wire import Ledger,encode,decode
from udp_fragments import fragment,Reassembler,HEADER


class UdpCarrier:
    def __init__(self,datagram_bytes,safety_timeout_s):
        fragment(b'validate',0,datagram_bytes)
        if not np.isfinite(safety_timeout_s) or safety_timeout_s<=0:raise ValueError('Positive finite safety timeout required')
        self.size=datagram_bytes;self.timeout=safety_timeout_s
        self.nodes={};self.attempt=0;self.closed=False

    def node(self,name):
        name=str(name)
        if name not in self.nodes:
            sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
            sock.bind(('127.0.0.1',0));sock.settimeout(.01);self.nodes[name]=sock
        return self.nodes[name]

    def deliver(self,message,sender,receiver):
        if self.closed:raise RuntimeError('Carrier closed')
        if str(sender)==str(receiver):raise ValueError('Remote message must cross different logical nodes')
        tx=self.node(sender);rx=self.node(receiver)
        packets=fragment(message,self.attempt,self.size);self.attempt+=1
        results=queue.Queue();errors=queue.Queue();stop=threading.Event()
        expected_peer=tx.getsockname();target=rx.getsockname();start=time.monotonic()
        def receive():
            assembler=Reassembler(self.timeout)
            try:
                while not stop.is_set():
                    if time.monotonic()-start>self.timeout:raise TimeoutError('UDP reassembly safety timeout')
                    try:packet,peer=rx.recvfrom(65535)
                    except socket.timeout:continue
                    if peer!=expected_peer:continue
                    restored=assembler.receive(packet,time.monotonic())
                    if restored is not None:results.put(restored);return
            except Exception as error:errors.put(error)
        thread=threading.Thread(target=receive,name='cif1-udp-receiver');thread.start()
        sent_bytes=0;sent_packets=0
        try:
            for index,packet in enumerate(packets):
                written=tx.sendto(packet,target)
                if written!=len(packet):raise IOError('Short UDP write')
                sent_bytes+=written;sent_packets+=1
                if index%32==31:time.sleep(.001)
            while results.empty():
                if not errors.empty():raise errors.get()
                if time.monotonic()-start>self.timeout:raise TimeoutError('UDP delivery failed; no original-feature bypass')
                thread.join(.001)
            restored=results.get_nowait()
        finally:
            stop.set();thread.join(1)
        if thread.is_alive():raise RuntimeError('Receiver thread failed to stop')
        # Equality is a validation assertion, not a substitute receive path.
        if restored!=message:raise AssertionError('UDP message bytes changed')
        return restored,dict(udp_datagrams=sent_packets,udp_payload_bytes=sent_bytes,
            udp_fragment_header_bytes=sent_packets*HEADER.size,
            socket_delivery_wall_ms=(time.monotonic()-start)*1000)

    def close(self):
        self.closed=True
        for sock in self.nodes.values():sock.close()
        self.nodes.clear()


class UdpLedger(Ledger):
    def __init__(self,datagram_bytes,safety_timeout_s):
        super().__init__();self.carrier=UdpCarrier(datagram_bytes,safety_timeout_s)

    def exchange(self,kind,sender,receiver,arrays,**extra):
        metadata=dict(kind=kind,sender=str(sender),receiver=str(receiver),frame=self.frame,
                      scene=self.scene,clock_domain='dataset_frame_index',message_id=self.next_id,**extra)
        self.next_id+=1
        encoded=encode(metadata,arrays)
        received,network=self.carrier.deliver(encoded,sender,receiver)
        restored_meta,restored=decode(received)
        if restored_meta!=metadata:raise AssertionError('UDP metadata changed')
        for name,a in arrays.items():
            if np.ascontiguousarray(a).tobytes()!=restored[name].tobytes():raise AssertionError('UDP tensor bits changed')
        self.events.append(dict(**metadata,application_bytes=len(received),
            payload_bytes=sum(a.nbytes for a in restored.values()),
            message_crc32=zlib.crc32(received),verified=True,**network))
        return restored

    def network_summary(self):
        kinds={};directions={}
        for event in self.events:
            for group,label in ((kinds,event['kind']),(directions,event['sender']+'->'+event['receiver'])):
                item=group.setdefault(label,dict(messages=0,udp_datagrams=0,udp_payload_bytes=0))
                item['messages']+=1;item['udp_datagrams']+=event['udp_datagrams'];item['udp_payload_bytes']+=event['udp_payload_bytes']
        return dict(message_classes_via_udp=sorted(kinds),messages=len(self.events),
            udp_datagrams=sum(e['udp_datagrams'] for e in self.events),
            udp_payload_bytes=sum(e['udp_payload_bytes'] for e in self.events),
            udp_fragment_header_bytes=sum(e['udp_fragment_header_bytes'] for e in self.events),
            socket_delivery_wall_ms_sum=sum(e['socket_delivery_wall_ms'] for e in self.events),
            by_kind=kinds,by_direction=directions,
            datagram_limit_bytes=self.carrier.size,
            scope='All declared CIF1 message classes actually cross localhost UDP, including reverse messages. Separate sockets per logical agent, receiver thread in same process. Blocking correctness audit; no emulated loss/rate/deadline/retry/radio, no model-process separation. Safety timeout and send pacing are test controls. Counts exclude UDP/IP/link headers. Wall time is not wireless latency.')

    def close(self):self.carrier.close()
