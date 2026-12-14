import unittest
from audit_power import allocation

class PowerTests(unittest.TestCase):
    def test_constant_psd_cancellation(self):
        for scs in (15000,30000):self.assertAlmostEqual(allocation(20e6,10,scs,'constant_reference_psd')['snr_change_db'],0.)
    def test_full_power_shift(self):
        self.assertAlmostEqual(allocation(20e6,10,15000,'full_power_on_allocated_band')['snr_change_db'],10.4575749056)
        self.assertAlmostEqual(allocation(20e6,10,30000,'full_power_on_allocated_band')['snr_change_db'],7.447274949)
    def test_invalid_inputs(self):
        for args in ((20e6,10,30000,'unknown'),(1e6,10,30000,'constant_reference_psd'),(20e6,1.5,15000,'constant_reference_psd')):
            with self.assertRaises(ValueError):allocation(*args)

if __name__=='__main__':unittest.main()
