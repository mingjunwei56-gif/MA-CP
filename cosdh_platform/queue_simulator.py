"""Logical-time shared FIFO link; no actual waiting or OS network changes."""
import argparse
import json
import math


def simulate(messages, rate_mbps, propagation_ms=0.0, drop_expired_waiting=True):
    assert rate_mbps > 0 and propagation_ms >= 0
    available = 0.0
    result = []
    ordered = sorted(enumerate(messages),key=lambda x:(x[1]['generated_ms'],x[0]))
    for _,message in ordered:
        generated = float(message['generated_ms'])
        deadline = float(message['deadline_ms'])
        assert generated >= 0 and deadline >= generated and message['bytes'] >= 0
        start = max(generated,available)
        row = dict(message,queue_wait_ms=start-generated)
        if drop_expired_waiting and start > deadline:
            row.update(status='expired_before_send',tx_start_ms=None,tx_end_ms=None,
                       arrival_ms=None,on_time=False)
        else:
            duration = message['bytes']*8/(rate_mbps*1000)
            end = start+duration
            arrival = end+propagation_ms
            available = end  # Propagation does not occupy the sender link.
            row.update(status='received_on_time' if arrival<=deadline else 'received_late',
                       tx_start_ms=start,tx_end_ms=end,arrival_ms=arrival,
                       transmission_ms=duration,on_time=arrival<=deadline)
        result.append(row)
    return result


def self_test():
    messages=[dict(id='A',generated_ms=0,deadline_ms=100,bytes=12000),
              dict(id='B',generated_ms=50,deadline_ms=150,bytes=12000),
              dict(id='C',generated_ms=60,deadline_ms=160,bytes=12000)]
    rows=simulate(messages,1)
    assert rows[0]['arrival_ms']==96 and rows[0]['on_time']
    assert rows[1]['queue_wait_ms']==46 and rows[1]['arrival_ms']==192 and not rows[1]['on_time']
    assert rows[2]['status']=='expired_before_send'
    clean=simulate(messages,math.inf)
    assert all(r['on_time'] and r['queue_wait_ms']==0 for r in clean)
    delayed=simulate(messages,math.inf,propagation_ms=110)
    assert all(r['status']=='received_late' for r in delayed)
    print(json.dumps(dict(rate_mbps=1,scope='Synthetic messages; shared FIFO, whole-message serialization, no preemption/retransmission. Not CoSDH AP.',events=rows),indent=2))
    print('QUEUE_SELF_TEST_OK')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true',required=True)
    parser.parse_args()
    self_test()
