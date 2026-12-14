import unittest
import numpy as np
from replay_closed import run_route,recover_sources

class ClosedTests(unittest.TestCase):
    def sources(self):
        a=np.arange(256,dtype=np.float16).reshape(4,8,8);b=a.copy();b[0,0,0]=7
        return [dict(key=('s','a','b',0),frame=i,array=x) for i,x in enumerate((a,b))]
    def test_clean_and_data_or_ack_loss(self):
        for kind in (None,'feature_update','feature_ack'):
            r=run_route(self.sources(),161,0.,303,kind)
            self.assertEqual(r['verified_snapshots'],2);self.assertEqual(r['recovery']['receiver_commits'],2)
            self.assertEqual(r['recovery']['attempts'],2+int(kind is not None))
            self.assertEqual(r['counts']['tb_erased'],int(kind is not None))
            self.assertEqual(r['recovery']['duplicates'],int(kind=='feature_ack'))
    def test_persistent_failure_no_ack_or_commit(self):
        r=run_route(self.sources(),421,1.,303)
        self.assertEqual(r['verified_snapshots'],0);self.assertEqual(r['skipped_after_failure'],1)
        self.assertEqual(r['recovery']['attempts'],3);self.assertEqual(r['recovery']['receiver_commits'],0)
        self.assertTrue(all(j['kind']=='feature_update' for j in r['jobs']))
    def test_actual_byte_source_extraction(self):
        import tempfile,hashlib
        from pathlib import Path
        from wire import encode as envelope
        from incremental_codec import encode
        sources=self.sources();key=sources[0]['key']
        control=envelope(dict(scene='s'),{})
        first,_=encode(key,sources[0]['array'],0,None)
        second,_=encode(key,sources[1]['array'],1,(0,sources[0]['array']))
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);rows=[]
            for i,payload in enumerate((control,first,second)):
                name=str(i)+'.bin';(base/name).write_bytes(payload)
                rows.append(dict(message_id=i,path=name,kind='control' if i==0 else 'feature_update',sender='a',receiver='b',frame=max(0,i-1),application_bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
            recovered=recover_sources(base,rows)
            self.assertEqual(len(recovered),2)
            for a,b in zip(recovered,sources):self.assertEqual(a['array'].tobytes(),b['array'].tobytes())

if __name__=='__main__':unittest.main()
