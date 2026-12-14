from fractions import Fraction
import json
from pathlib import Path
import unittest
from tbs import resource_tbs,quantize,SMALL_TBS


class TbsTests(unittest.TestCase):
    def test_small_table_and_large_boundaries(self):
        self.assertEqual(len(SMALL_TBS),93)
        self.assertEqual(quantize(24,Fraction(1,2)),24)
        self.assertEqual(quantize(3824,Fraction(1,2)),3824)
        self.assertEqual(quantize(3825,Fraction(1,2)),3840)
        self.assertEqual(quantize(10000,Fraction(1,2)),9992)
        self.assertEqual(quantize(10000,Fraction(1,5)),9984)
    def test_tie_rounds_up(self):
        # n=6, (Ninfo-24)/64=60.5, so Ninfo'=3904, TBS=3904.
        self.assertEqual(quantize(3896,Fraction(1,2)),3904)
    def test_resource_example(self):
        args=json.loads(Path(__file__).with_name('resource_case.json').read_text())['inputs']
        r=resource_tbs(**args,mcs=10)
        self.assertEqual(r['data_re'],1040)
        self.assertEqual(r['tbs_bits'],1416)
        self.assertEqual(resource_tbs(**args,mcs=20)['tbs_bits'],3496)
        with self.assertRaises(ValueError):resource_tbs(**dict(args,sci2_modulation_symbols=100000),mcs=10)


if __name__=='__main__':unittest.main()
