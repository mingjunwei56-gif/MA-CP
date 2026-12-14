"""Condition A bridge: complete CIF1 interface -> events -> actual UDP.

Unlimited service only. exchange remains a synchronous application adapter in
this zero-service condition; it deliberately rejects noninstant completion.
This is not the finite-budget frame orchestrator.
"""
import zlib
import numpy as np
from wire import encode,decode
from udp_wire import UdpLedger
from udp_interface import CompleteUdpInterface
from interface import WireSession
from event_network import MessageNetwork


class EventLedger(UdpLedger):
    def __init__(self,datagram_bytes,safety_timeout_s):
        super().__init__(datagram_bytes,safety_timeout_s)
        self._udp_stats={};self._messages={};self._sessions={};self._acks={};self._updates={}
        def carry(payload,sender,receiver):
            received,stats=self.carrier.deliver(payload,sender,receiver)
            mid=decode(received)[0]['message_id'];self._udp_stats[mid]=stats
            return received,stats
        self.network=MessageNetwork(datagram_bytes=datagram_bytes,rate_mbps=None,carrier=carry)

    def _current(self,kind,sender,receiver,scale=None,version=None):
        key=(self.scene,self.frame,kind,str(sender),str(receiver),scale,version)
        if key not in self._messages:raise ValueError('Required message has not been delivered: '+repr(key))
        return self._messages[key]

    def _session(self,requester,supplier):
        key=(self.scene,str(requester),str(supplier))
        if key not in self._sessions:raise ValueError('Session configuration not delivered')
        return self._sessions[key]

    def dependencies(self,kind,sender,receiver,extra):
        s,r=str(sender),str(receiver);scale=extra.get('scale');version=extra.get('version')
        deps=[]
        if kind=='receiver_pose':pass
        elif kind=='sender_pose_alignment':deps.append(self._current('receiver_pose',r,s))
        elif kind=='session_config':
            deps.extend([self._current('receiver_pose',s,r),self._current('sender_pose_alignment',r,s)])
        elif kind=='demand_feedback':deps.extend([self._session(s,r),self._current('receiver_pose',s,r)])
        elif kind=='supply_confidence_logits':deps.extend([self._session(r,s),self._current('sender_pose_alignment',s,r)])
        elif kind=='request_alignment_context':
            deps.extend([self._current('demand_feedback',s,r),self._current('sender_pose_alignment',r,s)])
        elif kind in ('feature_update','feature_refresh'):
            deps.extend([self._session(r,s),self._current('demand_feedback',r,s),self._current('request_alignment_context',r,s)])
            if kind=='feature_update' and extra.get('base_version') is not None:
                key=(self.scene,s,r,scale,extra['base_version'])
                if key not in self._acks:raise ValueError('Feature base ACK has not been delivered')
                deps.append(self._acks[key])
            if kind=='feature_refresh':deps.append(self._current('feature_nack',r,s,scale,version))
        elif kind in ('feature_ack','feature_nack'):
            key=(self.scene,self.frame,r,s,scale,version)
            if key not in self._updates:raise ValueError('No delivered update for ACK/NACK')
            deps.append(self._updates[key])
        elif kind=='late_detection_candidates':deps.append(self._current('sender_pose_alignment',s,r))
        else:raise ValueError('Undeclared message kind: '+kind)
        return list(dict.fromkeys(deps))

    def exchange(self,kind,sender,receiver,arrays,**extra):
        deps=self.dependencies(kind,sender,receiver,extra)
        metadata=dict(kind=kind,sender=str(sender),receiver=str(receiver),frame=self.frame,
            scene=self.scene,clock_domain='dataset_frame_index',message_id=self.next_id,**extra)
        self.next_id+=1;payload=encode(metadata,arrays)
        mid=self.network.submit(kind=kind,sender=sender,receiver=receiver,frame=self.frame,
            payload=payload,generated_ms=self.network.now_ms,dependencies=deps)
        # Unlimited zero-delay condition only: process current instant, never
        # jump to a future arrival to satisfy a blocking application request.
        self.network.advance_to(self.network.now_ms)
        if mid not in self.network.receipts:raise RuntimeError('Condition A bridge cannot wait for future delivery')
        receipt=self.network.receipts[mid];received_meta,restored=decode(receipt.payload)
        if received_meta!=metadata:raise AssertionError('Metadata changed')
        for name,a in arrays.items():
            if np.ascontiguousarray(a).tobytes()!=restored[name].tobytes():raise AssertionError('Payload bits changed')
        event=self.network.events[-1]
        if event['message_id']!=mid:raise AssertionError('Unexpected event ordering')
        self.events.append(dict(**metadata,application_bytes=len(receipt.payload),payload_bytes=sum(a.nbytes for a in restored.values()),
            message_crc32=zlib.crc32(receipt.payload),verified=True,**self._udp_stats.pop(metadata['message_id']),
            dependency_event_ids=deps,logical_generated_ms=event['generated_ms'],logical_ready_ms=event['ready_ms'],
            logical_tx_start_ms=event['tx_start_ms'],logical_completed_ms=event['completed_ms']))
        key=(self.scene,self.frame,kind,str(sender),str(receiver),extra.get('scale'),extra.get('version'))
        self._messages[key]=mid
        if kind=='session_config':self._sessions[(self.scene,str(sender),str(receiver))]=mid
        if kind in ('feature_update','feature_refresh'):
            self._updates[(self.scene,self.frame,str(sender),str(receiver),extra.get('scale'),extra.get('version'))]=mid
        if kind=='feature_ack':self._acks[(self.scene,str(receiver),str(sender),extra.get('scale'),extra.get('version'))]=mid
        return restored

    def event_summary(self):
        checks=all(self.network.jobs[d]['completed_ms']<=e['tx_start_ms'] for e in self.network.events for d in e['dependencies'])
        if not checks:raise AssertionError('Causal dependency violation')
        return dict(**self.network.summary(),dependency_edges=sum(len(e['dependencies']) for e in self.network.events),
            all_dependencies_delivered_before_send=checks,
            condition='A: unlimited logical budget, no loss, no propagation/compute delay; no physical frame period assigned',
            limitation='Synchronous application adapter valid only for instant delivery. Finite-rate source generation/frame deadline orchestration not yet implemented.')


class EventCompleteInterface(CompleteUdpInterface):
    def __init__(self,model,config_digest,checkpoint_digest,datagram_bytes,safety_timeout_s):
        super().__init__(model,config_digest,checkpoint_digest,datagram_bytes,safety_timeout_s)
        self.ledger.close()
        self.ledger=EventLedger(datagram_bytes,safety_timeout_s)
        self.session=WireSession(self.ledger)
