import unittest
from tb_reference import segment,decode_reference


class TbReferenceTests(unittest.TestCase):
    def test_base_graph_boundary_and_segmentation(self):
        self.assertEqual(segment(478,10)['bg'],2)
        self.assertEqual(segment(479,10)['bg'],1)
        self.assertEqual(segment(256,10)['cb_bits'],2080)
        self.assertEqual(segment(1024,10)['cb_count'],1)
        self.assertEqual(segment(4096,10)['cb_count'],4)
        self.assertEqual(segment(4096,10)['cb_bits'],8448)
    def test_reference_aggregation_and_curve_floor(self):
        curve=dict(bg=1,mcs=10,cb_size_bits=8192,sinr_db=[0,10,20],cbler=[1,.1,0])
        r=decode_reference(4096,10,10,[curve])
        self.assertEqual(r['curve_cb_bits'],8192)
        self.assertAlmostEqual(r['reference_tbler'],1-.9**4)
        self.assertEqual(r['cb_count'],4)
    def test_invalid_payload(self):
        for b in (0,-1,1.5,True):
            with self.assertRaises(ValueError):segment(b,10)
        with self.assertRaises(ValueError):segment(256,29)


if __name__=='__main__':unittest.main()
