import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from model_network import ModelChannelNetwork
from recovery_link import RecoveryLink

class ModelNetworkTests(unittest.TestCase):
    def test_tb_gate_controls_receiver_callback(self):
        for probability in (0.,1.):
            with tempfile.TemporaryDirectory() as tmp:
                directory=Path(tmp)
                (directory/'result.json').write_text(json.dumps(dict(schema='allocated-delivery-comparison-v1',trial_cases=1)))
                row=dict(frame=0,sender='a',receiver='b',assumed_condition='NLOS',mcs=20,tbs_bytes=421,reference=dict(reference_tbler=probability))
                (directory/'delivery_trials.jsonl').write_text(json.dumps(row)+'\n')
                actual=[]
                def carrier(payload,sender,receiver):actual.append(payload);return payload,{}
                n=ModelChannelNetwork(delivery_dir=directory,condition='NLOS',mcs=20,datagram_bytes=1200,rate_mbps=None,carrier=carrier)
                link=RecoveryLink(n,('scene','a','b',0),retry_timeout_ms=100,max_attempts=3)
                link.enqueue(np.ones((4,8,8),dtype=np.float16),frame=0);n.advance_to(1000.)
                if probability==0.:
                    self.assertEqual(link.receiver.commits,1);self.assertIsNone(link.current)
                    self.assertEqual(len(actual),2);self.assertEqual(link.summary()['confirmed_version'],0)
                else:
                    self.assertEqual(link.receiver.commits,0);self.assertIsNotNone(link.failed)
                    self.assertEqual(len(actual),0);self.assertEqual(len(n.losses),3)
                    self.assertTrue(all(e['kind']=='feature_update' for e in n.tb_events))

if __name__=='__main__':unittest.main()
