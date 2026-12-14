"""Conditional flat-SINR TB erasure adapter; not a calibrated PC5 model."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT,ROOT/'releases/packet_tb_c8',ROOT/'releases/phy_tb_c5'):
    sys.path.insert(0,str(path))
from packetization import pack,unpack
from udp_fragments import fragment,Reassembler
from reliable_incremental import Sender,ReceiverEndpoint
from tb_reference import decode_reference


def session(tbs,probability,seed,max_attempts=3):
    if not 0<=probability<=1:raise ValueError('Probability outside [0,1]')
    rng=random.Random(seed);sender=Sender(('c10','s','r',0),1.);receiver=ReceiverEndpoint(sender.key)
    array=np.arange(2048,dtype=np.float16).reshape(4,16,32)
    sender.prepare(array);attempt_id=0
    stats=dict(tb_attempted=0,tb_erased=0,padded_mac_bytes=0,
               data_attempts=0,ack_messages_generated=0,datagrams_delivered=0)
    def carry(message,now):
        nonlocal attempt_id
        attempt_id+=1;assembler=Reassembler(10.);complete=None
        for datagram in fragment(message,attempt_id,1200):
            blocks=pack(datagram,tbs);received=[]
            for b in blocks:
                stats['tb_attempted']+=1;stats['padded_mac_bytes']+=len(b['wire'])
                if rng.random()<probability:stats['tb_erased']+=1
                else:received.append(b['wire'])
            packet=unpack(received)
            if packet is not None:
                stats['datagrams_delivered']+=1
                result=assembler.receive(packet,now)
                if result is not None:complete=result
        return complete
    for attempt in range(max_attempts):
        now=2.*attempt;message=sender.poll(now);stats['data_attempts']+=1
        received=carry(message,now)
        if received is None:continue
        _,ack=receiver.receive(received);stats['ack_messages_generated']+=1
        feedback=carry(ack,now)
        if feedback is not None and sender.feedback(feedback):break
    exact=False
    if sender.pending is None:
        exact=(sender.base[1].tobytes()==array.tobytes() and receiver.decoder.cache[sender.key][1].tobytes()==array.tobytes())
        if not exact:raise AssertionError('Acknowledged cache corruption')
    return dict(seed=seed,verified=exact,pending=sender.pending is not None,
                receiver_commits=receiver.commits,retransmissions=sender.retransmissions,stats=stats)


def main():
    p=argparse.ArgumentParser();p.add_argument('--resources-result',required=True)
    p.add_argument('--output-dir',required=True);p.add_argument('--seed',type=int,default=303)
    o=p.parse_args();out=Path(o.output_dir);out.mkdir(parents=True,exist_ok=False)
    curve_path=ROOT/'releases/phy_reference_c4/curves.json'
    curves=json.loads(curve_path.read_text(encoding='utf8'))['curves']
    resource_path=Path(o.resources_result);resources=json.loads(resource_path.read_text(encoding='utf8'))
    cases=[]
    for resource in resources['cases']:
        tbs=resource['tbs_bytes'];mcs=resource['mcs']
        # First identify actual curve chosen for this TBS, rather than reuse C4's CB3840.
        detail=decode_reference(tbs,mcs,0.,curves)
        curve=next(c for c in curves if (c['bg'],c['mcs'],c['cb_size_bits'])==(detail['lookup_bg'],mcs,detail['curve_cb_bits']))
        middle=next((x for x,y in zip(curve['sinr_db'],curve['cbler']) if 0<y<1),None)
        points=[('below_grid_diagnostic',curve['sinr_db'][0]-1),('above_grid_diagnostic',curve['sinr_db'][-1]+1)]
        if middle is not None:points.append(('recorded_transition_diagnostic',middle))
        for label,sinr in points:
            error=decode_reference(tbs,mcs,sinr,curves)
            probability=error['reference_tbler']
            cases.append(dict(mcs=mcs,tbs_bytes=tbs,point=label,flat_sinr_db=sinr,
                reference=error,trial=session(tbs,probability,o.seed)))
    result=dict(schema='conditional-reference-tb-channel-v1',cases=cases,
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (resource_path,curve_path)},
        assumptions=['Independent Bernoulli erasure per TB and attempt, same constant flat SINR for data and ACK.',
        'Transition and boundary SINRs selected from reference grid for adapter diagnostics, not deployment scenarios.',
        'Three whole-message attempts; synthetic timeout; no HARQ, SCI failure, fading, interference, MAC competition, slots or physical timing.',
        'Original scalar CTTC curve/segmentation conventions retained, including out-of-grid 0/1; no measured reliability claim.',
        'Offline only; no UDP sockets or detector/AP. Incomplete attempts discarded.'])
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    for c in cases:print('MCS',c['mcs'],c['point'],'TBLER',round(c['reference']['reference_tbler'],6),'verified',c['trial']['verified'],'attempts',c['trial']['stats']['data_attempts'])
    print('CONDITIONAL_TB_CHANNEL_OK',out/'result.json')


if __name__=='__main__':main()
