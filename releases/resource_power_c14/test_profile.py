import unittest
from build_profile import derive

class ProfileTests(unittest.TestCase):
    def test_reference_grid_and_power_conservation(self):
        d=derive(20e6,30000,10,23.,9.,290.)
        self.assertEqual(d['grid_prbs'],55)
        self.assertEqual(d['grid_bandwidth_hz'],19.8e6)
        self.assertEqual(d['allocated_bandwidth_hz'],3.6e6)
        self.assertAlmostEqual(d['allocated_vs_grid_snr_change_db'],0.)
        self.assertAlmostEqual(10**(d['allocated_tx_dbm']/10)*5.5,10**(23./10))
    def test_full_grid_and_bad_grant(self):
        self.assertEqual(derive(20e6,30000,55,23.,9.,290.)['allocated_tx_dbm'],23.)
        with self.assertRaises(ValueError):derive(20e6,30000,56,23.,9.,290.)

if __name__=='__main__':unittest.main()
