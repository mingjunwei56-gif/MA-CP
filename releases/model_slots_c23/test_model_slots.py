import json
from pathlib import Path
import sys
import tempfile
import unittest
from slot_pilot_network import ROOT,SlotPilotNetwork,check_slot_timing
for path in (ROOT/'releases/general_comm_flow_b2',ROOT/'releases/general_comm_sender_b1',ROOT/'releases/channel_interface_v1',
             ROOT/'releases/channel_interface_udp_v1',ROOT/'releases/general_comm_reliable_flow_b10',ROOT/'releases/general_comm_frames_b4'):
    sys.path.insert(0,str(path))
from reliable_flow import ReliableFlow
from test_reliable_flow import bundle
from frame_clock import FrameClock

class ModelSlotTests(unittest.TestCase):
    def test_deadline_views_respect_slot_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            (directory/'result.json').write_text(json.dumps(dict(schema='allocated-delivery-comparison-v1',trial_cases=2)))
            rows=[dict(frame=i,sender='a',receiver='ego',assumed_condition='LOS',mcs=20,tbs_bytes=421,reference=dict(reference_tbler=0.)) for i in range(2)]
            (directory/'delivery_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            n=SlotPilotNetwork(delivery_dir=directory,condition='LOS',mcs=20,datagram_bytes=1200,rate_mbps=999.,carrier=lambda p,s,r:(p,{}),
                frozen_profile=ROOT/'runs/channel14_resource_power/profile.json',grant_policy=ROOT/'releases/resource_clock_c22/grant_policy.json')
            flow=ReliableFlow(n,retry_timeout_ms=100,max_attempts=3,scene='s',sender='a',receiver='ego',session_config={},select_latents=lambda raw,*args:raw)
            views=[]
            def generate(frame,time):flow.capture(frame,bundle())
            def detect(frame,time):views.append(flow.view_at_deadline(frame,time))
            FrameClock(n,period_ms=10,deadline_ms=1).run(2,on_generate=generate,on_deadline=detect)
            self.assertEqual(views[0]['features'],{})
            self.assertIsNone(views[0]['late_candidates'])
            self.assertFalse(n.expected_clean);self.assertTrue(n.lossless_reference)
            result=check_slot_timing(n,{'a':flow},[],2,'clean')
            self.assertEqual(result['status'],'SLOT_TIMING_CHECKED')
            self.assertTrue(all(r.completed_ms<=n.now_ms for r in n.receipts.values()))

if __name__=='__main__':unittest.main()
