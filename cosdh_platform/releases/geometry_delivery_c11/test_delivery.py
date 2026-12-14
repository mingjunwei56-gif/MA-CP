import copy
import unittest
from evaluate_delivery import validate_budget

class InputTests(unittest.TestCase):
    def setUp(self):
        self.summary=dict(schema='conditional-link-budget-v1',deployment_calibrated=False,cases=1)
        self.row=dict(frame=0,sender='s',receiver='r',assumed_condition='LOS',distance_proxy_m=50.,
                      noise_limited_snr_db=30.,received_power_dbm=-60.,equivalent_input_noise_dbm=-90.)
    def test_valid_input(self):validate_budget(self.summary,[self.row])
    def test_invalid_arithmetic(self):
        row=dict(self.row,noise_limited_snr_db=31.)
        with self.assertRaises(ValueError):validate_budget(self.summary,[row])
    def test_invalid_state_count_and_duplicate(self):
        with self.assertRaises(ValueError):validate_budget(self.summary,[])
        with self.assertRaises(ValueError):validate_budget(self.summary,[dict(self.row,assumed_condition='unknown')])
        with self.assertRaises(ValueError):validate_budget(dict(self.summary,cases=2),[self.row,self.row])

if __name__=='__main__':unittest.main()
