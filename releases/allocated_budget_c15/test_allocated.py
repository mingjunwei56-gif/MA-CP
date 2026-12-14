import copy
import json
import unittest
from evaluate_allocated import ROOT,calculate,convert,prepare

class AllocatedTests(unittest.TestCase):
    def setUp(self):
        self.frozen=json.loads((ROOT/'runs/channel14_resource_power/profile.json').read_text())
        self.prior=dict(profile=self.frozen['inherited_radio_profile'],assumptions=json.loads((ROOT/'releases/channel_budget_c3/budget_assumptions.json').read_text()))
    def test_budget_delta_and_preservation(self):
        for loss in (81.25,102.45):
            old=calculate(pathloss_db=loss,tx_power_dbm=23.,tx_gain_dbi=0.,rx_gain_dbi=0.,additional_loss_db=0.,bandwidth_hz=20e6,noise_figure_db=9.,reference_temperature_k=290.)
            row=dict(pathloss_db=loss,**old);saved=copy.deepcopy(row)
            new=convert(row,self.prior,self.frozen)
            self.assertAlmostEqual(new['snr_change_vs_original_db'],.043648054)
            self.assertEqual(row,saved)
            self.assertLess(new['received_power_dbm'],old['received_power_dbm'])
            self.assertLess(new['equivalent_input_noise_dbm'],old['equivalent_input_noise_dbm'])
    def test_tampered_profile_or_budget_rejected(self):
        bad=copy.deepcopy(self.frozen);bad['derived']['allocated_tx_dbm']=23.
        with self.assertRaises(ValueError):prepare(self.prior,bad)
        bad=copy.deepcopy(self.prior);bad['assumptions']['interference']['value']='included'
        with self.assertRaises(ValueError):prepare(bad,self.frozen)

if __name__=='__main__':unittest.main()
