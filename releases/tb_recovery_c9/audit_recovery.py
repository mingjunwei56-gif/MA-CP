"""Deterministic TB erasure through existing CI01/UF01 endpoints; virtual clock."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'releases/packet_tb_c8'))
from packetization import pack,unpack
from udp_fragments import fragment,Reassembler
from reliable_incremental import Sender,ReceiverEndpoint


def run_case(tbs, fault, max_attempts=3):
    key=('fixture_scene','sender','receiver',0)
    sender=Sender(key,1.0);receiver=ReceiverEndpoint(key)
    ledger=dict(tb_attempted=0,tb_erased=0,padded_mac_bytes=0,
                datagrams_attempted=0,datagrams_delivered=0,data_attempts=0,
                incomplete_message_acks=0,duplicate_commits=0)
    injected=False;attempt_id=0;now=0.;verified=0;events=[]

    def carry(message,kind,drop):
        nonlocal attempt_id
        attempt_id+=1;assembly=Reassembler(10.);complete=None
        for di,datagram in enumerate(fragment(message,attempt_id,1200)):
            blocks=pack(datagram,tbs);ledger['datagrams_attempted']+=1
            ledger['tb_attempted']+=len(blocks)
            ledger['padded_mac_bytes']+=sum(len(b['wire']) for b in blocks)
            erase=drop and di==0
            ledger['tb_erased']+=int(erase)
            received=unpack([b['wire'] for bi,b in enumerate(blocks) if not (erase and bi==0)])
            if received is not None:
                ledger['datagrams_delivered']+=1
                result=assembly.receive(received,now)
                if result is not None:complete=result
        return complete

    snapshots=[]
    a=np.arange(2048,dtype=np.float16).reshape(4,16,32);snapshots.append(a)
    b=a.copy();b[0,0,0]=7;snapshots.append(b)
    for index,array in enumerate(snapshots):
        sender.prepare(array)
        for retry in range(max_attempts):
            now+=2.;message=sender.poll(now)
            if message is None:raise AssertionError('Expected pending transmission')
            ledger['data_attempts']+=1
            drop_data=fault=='persistent_data' or (fault=='first_data_tb' and not injected)
            if drop_data:injected=True
            received=carry(message,'data',drop_data)
            if received is None:
                events.append(dict(snapshot=index,attempt=retry+1,event='no_complete_message_no_ack'))
                continue
            commits_before=receiver.commits
            restored,ack=receiver.receive(received)
            if receiver.commits==commits_before:ledger['duplicate_commits']+=1
            drop_ack=fault=='first_ack_tb' and not injected
            if drop_ack:injected=True
            feedback=carry(ack,'ack',drop_ack)
            if feedback is not None and sender.feedback(feedback):
                cached=receiver.decoder.cache[key][1]
                if cached.tobytes()!=array.tobytes():raise AssertionError('Cache differs')
                if sender.base[1].tobytes()!=array.tobytes():raise AssertionError('Sender base differs')
                verified+=1;events.append(dict(snapshot=index,attempt=retry+1,event='acknowledged_exact'))
                break
        if sender.pending is not None:break
    return dict(tbs_bytes=tbs,fault=fault,verified_snapshots=verified,
        receiver_commits=receiver.commits,retransmissions=sender.retransmissions,
        pending=sender.pending is not None,attempt_limit_reached=sender.pending is not None,
        ledger=ledger,events=events)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);o=p.parse_args()
    out=Path(o.output_dir);out.mkdir(parents=True,exist_ok=False)
    cases=[run_case(tbs,fault) for tbs in (161,421)
           for fault in ('clean','first_data_tb','first_ack_tb','persistent_data')]
    result=dict(schema='tb-to-incremental-recovery-v1',cases=cases,
        scope='Offline deterministic whole-TB erasure fixture, virtual retry clock. Existing CI01 endpoints and UF01 fragmentation. Both data and ACK use C8 packing. No sockets, radio probability, HARQ, slots, deadline, detector or AP. One datagram assembly context per message attempt; incomplete attempts discarded. Bounded harness stops after three attempts; pending state retained, not silently acknowledged.')
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for c in cases:print(c['tbs_bytes'],c['fault'],'verified:',c['verified_snapshots'],'retries:',c['retransmissions'],'erased_TB:',c['ledger']['tb_erased'],'pending:',c['pending'])
    print('TB_RECOVERY_AUDIT_OK',out/'result.json')


if __name__=='__main__':main()
