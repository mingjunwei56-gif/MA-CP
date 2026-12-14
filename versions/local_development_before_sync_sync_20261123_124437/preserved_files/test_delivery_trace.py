import json
import tempfile
from pathlib import Path
import unittest
from delivery_trace import DeliveryTrace


class TraceTests(unittest.TestCase):
    def test_strict_workload_binding(self):
        doc=dict(source='Synthetic unit test only',time_domain='scene-local logical',
                 completion_definition='Full verified message',units='ms',messages=[dict(
                     scene='0',frame=0,sender='a',receiver='b',scale=0,version=0,
                     encoded_bytes=80,generated_ms=0,deadline_ms=10,completed_ms=11)])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'trace.json';path.write_text(json.dumps(doc))
            trace=DeliveryTrace(path)
            with self.assertRaises(ValueError):trace.lookup(0,0,'a','b',0,dict(version=0,data_bytes=81))
            row=trace.lookup(0,0,'a','b',0,dict(version=0,data_bytes=80))
            self.assertGreater(row['completed_ms'],row['deadline_ms']);trace.finish()
            with self.assertRaises(ValueError):trace.lookup(0,0,'a','b',0,dict(version=0,data_bytes=80))
            doc['messages'][0]['completed_ms']=None;path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):DeliveryTrace(path).lookup(0,0,'a','b',0,dict(version=0,data_bytes=80))


if __name__=='__main__':unittest.main(verbosity=2)
