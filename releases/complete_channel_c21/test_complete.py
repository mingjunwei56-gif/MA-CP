import json
from pathlib import Path
import sys
import tempfile
import unittest
from complete_network import ROOT,CompleteChannelNetwork,KINDS
for path in (ROOT/'releases/general_comm_flow_b2',ROOT/'releases/general_comm_sender_b1',
             ROOT/'releases/channel_interface_v1',ROOT/'releases/channel_interface_udp_v1',
             ROOT/'releases/general_comm_reliable_flow_b10'):
    sys.path.insert(0,str(path))
from reliable_flow import ReliableFlow
from test_reliable_flow import bundle

class CompleteTests(unittest.TestCase):
    def test_causal_controls_features_and_late(self):
        for probability in (0.,1.):
            with tempfile.TemporaryDirectory() as tmp:
                directory=Path(tmp)
                (directory/'result.json').write_text(json.dumps(dict(schema='allocated-delivery-comparison-v1',trial_cases=1)))
                row=dict(frame=0,sender='a',receiver='ego',assumed_condition='NLOS',mcs=20,tbs_bytes=421,reference=dict(reference_tbler=probability))
                (directory/'delivery_trials.jsonl').write_text(json.dumps(row)+'\n')
                n=CompleteChannelNetwork(delivery_dir=directory,condition='NLOS',mcs=20,datagram_bytes=1200,rate_mbps=None,carrier=lambda p,s,r:(p,{}))
                f=ReliableFlow(n,retry_timeout_ms=100,max_attempts=3,scene='s',sender='a',receiver='ego',session_config={},select_latents=lambda raw,*args:raw)
                f.capture(0,bundle());n.advance_to(1000.)
                view=f.view_at_deadline(0,1000.)
                if probability==0.:
                    self.assertEqual(len(view['features']),3);self.assertIsNotNone(view['late_candidates'])
                    kinds={e['kind'] for e in n.tb_events}
                    self.assertEqual(kinds,KINDS-{'feature_nack'})
                    self.assertTrue(all(t['confirmed'] for t in f.control_transfers))
                else:
                    self.assertEqual(view['features'],{});self.assertIsNone(view['late_candidates'])
                    self.assertEqual(f.links,{});self.assertEqual(len(n.receipts),0)
                    self.assertEqual(len(n.tb_events),3)
                    self.assertTrue(all(e['kind']=='receiver_pose' for e in n.tb_events))
                    self.assertEqual(f.failures[0]['reason'],'control_retry_exhausted')

if __name__=='__main__':unittest.main()
