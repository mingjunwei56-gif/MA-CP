import hashlib
from pathlib import Path
import tempfile
import unittest
from replay_bytes import replay,load_payload

class ReplayTests(unittest.TestCase):
    def test_real_multidatagram_bytes_and_loss(self):
        payload=bytes(range(256))*30
        for tbs in (161,421):
            clean=replay(payload,tbs,0.,303,1)
            self.assertTrue(clean['complete']);self.assertGreater(clean['stats']['datagrams'],1)
            lost=replay(payload,tbs,1.,303,1)
            self.assertFalse(lost['complete']);self.assertEqual(lost['stats']['datagrams_complete'],0)
            self.assertEqual(clean['stats']['padded_mac_bytes'],lost['stats']['padded_mac_bytes'])
    def test_reproducibility(self):
        self.assertEqual(replay(b'x'*2400,161,.02,303,7),replay(b'x'*2400,161,.02,303,7))
    def test_capture_integrity_and_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);(base/'a.bin').write_bytes(b'abc')
            row=dict(path='a.bin',application_bytes=3,sha256=hashlib.sha256(b'abc').hexdigest())
            self.assertEqual(load_payload(base,row),b'abc')
            with self.assertRaises(ValueError):load_payload(base,dict(row,sha256='bad'))
            with self.assertRaises(ValueError):load_payload(base,dict(row,path='../escape'))

if __name__=='__main__':unittest.main()
