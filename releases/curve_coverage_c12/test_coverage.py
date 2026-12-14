import unittest
from check_coverage import coverage,audit,decode_reference

class CoverageTests(unittest.TestCase):
    def test_boundaries_and_signed_distances(self):
        self.assertEqual(coverage(2.,3.,5.)['outside_distance_db'],1.)
        self.assertEqual(coverage(6.,3.,5.)['db_above_upper'],1.)
        for x in (3.,4.,5.):self.assertEqual(coverage(x,3.,5.)['region'],'sample_floor')
        with self.assertRaises(ValueError):coverage(float('nan'),3.,5.)
    def test_real_curve_reference_and_tamper(self):
        import json
        from check_coverage import ROOT
        curves=json.loads((ROOT/'releases/phy_reference_c4/curves.json').read_text())['curves']
        row=dict(frame=0,sender='s',receiver='r',assumed_condition='LOS',mcs=10,tbs_bytes=161,flat_sinr_proxy_db=33.)
        row['reference']=decode_reference(161,10,33.,curves)
        result=audit([row],curves)[0]
        self.assertEqual(result['region'],'above_reference_grid')
        self.assertGreater(result['outside_distance_db'],0)
        row['reference']=dict(row['reference'],reference_tbler=.1)
        with self.assertRaises(ValueError):audit([row],curves)

if __name__=='__main__':unittest.main()
