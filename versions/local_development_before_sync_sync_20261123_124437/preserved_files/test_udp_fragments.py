import unittest
from udp_fragments import fragment,Reassembler


class FragmentTests(unittest.TestCase):
    def test_reorder_duplicate_and_missing(self):
        message=bytes(range(256))*100;p=fragment(message,0,1200);r=Reassembler(1)
        self.assertIsNone(r.receive(p[-1],0))
        self.assertIsNone(r.receive(p[-1],0))
        for x in p[:-2]:self.assertIsNone(r.receive(x,0))
        self.assertEqual(r.receive(p[-2],0),message)

    def test_new_attempt_and_corruption(self):
        p=fragment(b'a'*3000,0,1200);r=Reassembler(1)
        r.receive(p[0],0)
        q=fragment(b'b'*3000,1,1200);r.receive(q[0],2)
        self.assertIsNone(r.receive(p[1],2))
        r.receive(q[1],2)
        with self.assertRaises(ValueError):r.receive(q[2][:-1]+b'c',2)


if __name__=='__main__':unittest.main(verbosity=2)
