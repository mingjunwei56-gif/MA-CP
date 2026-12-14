import json
import unittest
from compare_delivery import ROOT,compare_one,decode_reference,session

class ComparisonTests(unittest.TestCase):
    def setUp(self):self.curves=json.loads((ROOT/'releases/phy_reference_c4/curves.json').read_text())['curves']
    def test_paired_same_seed_unchanged_and_changed(self):
        old=dict(frame=0,sender='s',receiver='r',assumed_condition='NLOS',mcs=20,tbs_bytes=421,flat_sinr_proxy_db=0.)
        old['reference']=decode_reference(421,20,0.,self.curves)
        old['trial']=session(421,old['reference']['reference_tbler'],303)
        row=dict(old,original_fullband_budget=dict(noise_limited_snr_db=0.),noise_limited_snr_db=.043648)
        same=compare_one(old,row,self.curves)
        self.assertFalse(same['trial_changed']);self.assertFalse(same['delivery_changed'])
        changed=compare_one(old,dict(row,noise_limited_snr_db=40.),self.curves)
        self.assertTrue(changed['delivery_changed']);self.assertTrue(changed['tbler_changed'])
    def test_tamper_rejected(self):
        old=dict(frame=0,sender='s',receiver='r',assumed_condition='LOS',mcs=10,tbs_bytes=161,flat_sinr_proxy_db=0.,reference={})
        with self.assertRaises(ValueError):compare_one(old,dict(old,original_fullband_budget=dict(noise_limited_snr_db=0.)),self.curves)

if __name__=='__main__':unittest.main()
