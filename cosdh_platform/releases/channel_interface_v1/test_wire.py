import unittest
import numpy as np
from wire import encode,decode,Ledger


class WireTests(unittest.TestCase):
    def test_numeric_bits_and_empty_candidates(self):
        for arrays in ({'features':np.array([0.,-0.,1.],dtype='<f2'),'pose':np.eye(4,dtype='<f8')},
                       {'boxes':np.zeros((0,7),dtype='<f4'),'logits':np.zeros(0,dtype='<f4')}):
            metadata={'kind':'test','frame':1};message=encode(metadata,arrays);meta,out=decode(message)
            self.assertEqual(meta,metadata)
            for name,a in arrays.items():self.assertEqual(a.tobytes(),out[name].tobytes())
            bad=bytearray(message);bad[-1]^=1
            with self.assertRaises(ValueError):decode(bytes(bad))

    def test_ledger_and_invalid_dtype(self):
        ledger=Ledger();ledger.begin(0,0)
        ledger.exchange('demand','ego','a',{'bitmap':np.zeros(10,dtype=np.uint8)})
        s=ledger.summary();self.assertEqual(s['messages'],1);self.assertGreater(s['application_bytes'],10)
        with self.assertRaises(ValueError):encode({}, {'bad':np.array(['hello'])})


if __name__=='__main__':unittest.main(verbosity=2)
