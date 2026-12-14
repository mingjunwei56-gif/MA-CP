import unittest
from link_budget import calculate


class BudgetTests(unittest.TestCase):
    def run_budget(self,**changes):
        args=dict(pathloss_db=80.,tx_power_dbm=23.,tx_gain_dbi=0.,rx_gain_dbi=0.,additional_loss_db=0.,
            bandwidth_hz=20e6,noise_figure_db=9.,reference_temperature_k=290.)
        args.update(changes);return calculate(**args)
    def test_units_and_power_arithmetic(self):
        r=self.run_budget();self.assertEqual(r['received_power_dbm'],-57.)
        self.assertAlmostEqual(r['thermal_noise_dbm'],-100.965,places=3)
        self.assertAlmostEqual(r['equivalent_input_noise_dbm'],-91.965,places=3)
    def test_bandwidth_increases_noise_not_received_total_power(self):
        a=self.run_budget();b=self.run_budget(bandwidth_hz=200e6)
        self.assertAlmostEqual(b['equivalent_input_noise_dbm']-a['equivalent_input_noise_dbm'],10.)
        self.assertEqual(a['received_power_dbm'],b['received_power_dbm'])
    def test_gain_loss_and_invalid(self):
        self.assertEqual(self.run_budget(tx_gain_dbi=2,additional_loss_db=3)['received_power_dbm'],-58.)
        with self.assertRaises(ValueError):self.run_budget(bandwidth_hz=0)
        with self.assertRaises(ValueError):self.run_budget(pathloss_db=float('nan'))


if __name__=='__main__':unittest.main()
