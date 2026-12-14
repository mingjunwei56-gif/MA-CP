import json
from pathlib import Path
import tempfile
import unittest
from slot_network import ROOT,service_plan,SlotNetwork

class ClockTests(unittest.TestCase):
    def test_exact_tb_counts_and_slot_alignment(self):
        a=service_plan(b'x'*1172,421,0.,.5)
        self.assertEqual(a['tb_count'],3);self.assertEqual(a['last_tb_finish_ms'],1.5)
        b=service_plan(b'x'*1172,161,.1,.5)
        self.assertEqual(b['tb_count'],9);self.assertEqual(b['first_grant_ms'],.5)
        self.assertEqual(b['last_tb_finish_ms'],5.)
        self.assertEqual(service_plan(b'x'*1172,421,0.,.5,2)['last_tb_finish_ms'],2.5)
        self.assertEqual(service_plan(b'x'*1200,421,0.,.5)['tb_count'],4)
    def test_receiver_only_after_reserved_service_finishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            (directory/'result.json').write_text(json.dumps(dict(schema='allocated-delivery-comparison-v1',trial_cases=1)))
            row=dict(frame=0,sender='a',receiver='b',assumed_condition='LOS',mcs=20,tbs_bytes=421,reference=dict(reference_tbler=0.))
            (directory/'delivery_trials.jsonl').write_text(json.dumps(row)+'\n')
            calls=[]
            n=SlotNetwork(delivery_dir=directory,condition='LOS',mcs=20,datagram_bytes=1200,rate_mbps=999.,carrier=lambda p,s,r:(p,{}),
                          frozen_profile=ROOT/'runs/channel14_resource_power/profile.json',grant_policy=Path(__file__).with_name('grant_policy.json'))
            n.submit(kind='receiver_pose',sender='a',receiver='b',frame=0,payload=b'x'*1172,generated_ms=.1,on_delivery=lambda r:calls.append(r))
            n.advance_to(1.99);self.assertEqual(calls,[])
            n.advance_to(2.);self.assertEqual(len(calls),1)
            self.assertEqual(calls[0].payload,b'x'*1172);self.assertIsNone(n.rate_mbps)
            self.assertEqual(n.counts['tb_attempted'],n.service_events[0]['tb_count'])

if __name__=='__main__':unittest.main()
