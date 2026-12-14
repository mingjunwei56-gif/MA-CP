import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'general_comm_events_v1'))
from event_network import MessageNetwork
from delayed_network import DelayedMessageNetwork


def make(delay):
    return DelayedMessageNetwork(additional_delay_ms=delay,datagram_bytes=1200,
        rate_mbps=1.024,carrier=lambda p,s,r:(p,{}))

def send(n,frame=0,callback=None):
    return n.submit(kind='data',sender='a',receiver='b',frame=frame,
        payload=b'x'*100,generated_ms=n.now_ms,on_delivery=callback)


class DelayTests(unittest.TestCase):
    def test_zero_delay_matches_previous_core_fields(self):
        old=MessageNetwork(datagram_bytes=1200,rate_mbps=1.024,carrier=lambda p,s,r:(p,{}))
        new=make(0)
        for n in (old,new):send(n);send(n,1);n.advance_to(10)
        for expected,actual in zip(old.events,new.events):
            self.assertEqual(expected,{k:actual[k] for k in expected})

    def test_service_frees_before_arrival(self):
        n=make(10);send(n);send(n,1);n.advance_to(2)
        self.assertEqual(n.jobs[1]['tx_start_ms'],1)
        self.assertEqual(n.jobs[0]['state'],'in_flight')
        self.assertEqual(len(n.receipts),0)
        n.advance_to(11)
        self.assertEqual(n.receipts[0].completed_ms,11)
        self.assertNotIn(1,n.receipts)

    def test_ack_is_generated_only_after_arrival_and_delayed_again(self):
        n=make(10)
        def ack(receipt):
            n.submit(kind='ack',sender='b',receiver='a',frame=0,payload=b'a'*100,
                generated_ms=n.now_ms,dependencies=[receipt.message_id])
        send(n,callback=ack);n.advance_to(10)
        self.assertEqual(len(n.jobs),1)
        n.advance_to(11)
        self.assertEqual(n.jobs[1]['generated_ms'],11)
        n.advance_to(22)
        self.assertEqual(n.receipts[1].completed_ms,22)

    def test_deadline_checks_arrival_not_transmission_end(self):
        n=make(10);send(n);n.advance_to(5)
        self.assertEqual(n.available(receiver='b',frame=0,deadline_ms=5),[])
        n.advance_to(11)
        self.assertEqual(len(n.available(receiver='b',frame=0,deadline_ms=11)),1)


if __name__=='__main__':unittest.main()
