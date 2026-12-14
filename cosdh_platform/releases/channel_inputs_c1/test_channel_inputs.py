import math
import unittest
from pathloss import pathloss_db


class PathlossTests(unittest.TestCase):
    def test_table_reference_at_one_ghz_one_metre(self):
        self.assertAlmostEqual(pathloss_db(1,1,scenario='urban',condition='LOS'),38.77)
        self.assertAlmostEqual(pathloss_db(1,1,scenario='highway',condition='LOS'),32.4)
        self.assertAlmostEqual(pathloss_db(1,1,scenario='urban',condition='NLOS'),36.85)
    def test_tenfold_distance_slope(self):
        self.assertAlmostEqual(pathloss_db(100,5.9,scenario='urban',condition='LOS')-pathloss_db(10,5.9,scenario='urban',condition='LOS'),16.7)
    def test_unknown_condition_not_guessed(self):
        for cond in ('unknown','NLOSv'):
            with self.assertRaises(ValueError):pathloss_db(30,5.9,scenario='urban',condition=cond)
        with self.assertRaises(ValueError):pathloss_db(0,5.9,scenario='urban',condition='LOS')


if __name__=='__main__':unittest.main()
