import json
from pathlib import Path
import unittest
from sci2 import tbs_sci2_symbols,FIELDS_2A
from derive_resources import derive


class SciTests(unittest.TestCase):
    def test_fields_rate_and_cap(self):
        self.assertEqual(sum(FIELDS_2A.values()),35)
        a=tbs_sci2_symbols(rate1024=340,beta_index=1,scaling='.5',eligible_re=1200)
        self.assertEqual(a['requested_symbols'],112)
        self.assertEqual(a['sci2_symbols_for_tbs'],112)
        b=tbs_sci2_symbols(rate1024=340,beta_index=1,scaling='.5',eligible_re=100)
        self.assertEqual(b['sci2_symbols_for_tbs'],50)
        self.assertTrue(b['cap_active'])
    def test_replaces_hand_filled_input(self):
        p=json.loads((Path(__file__).resolve().parents[1]/'resource_tbs_c6/resource_case.json').read_text())
        a=derive(p,10,1,'.5');b=derive(p,20,1,'.5')
        self.assertEqual(a['data_re'],968);self.assertEqual(a['tbs_bytes'],161)
        self.assertEqual(b['sci2_symbols_for_tbs'],67);self.assertEqual(b['tbs_bytes'],421)
        p['inputs']['sci2_modulation_symbols']=999999
        self.assertEqual(derive(p,10,1,'.5')['tbs_bytes'],161)
    def test_reserved_config_rejected(self):
        with self.assertRaises(ValueError):tbs_sci2_symbols(rate1024=340,beta_index=19,scaling='.5',eligible_re=1200)
        with self.assertRaises(ValueError):tbs_sci2_symbols(rate1024=340,beta_index=1,scaling='.4',eligible_re=1200)


if __name__=='__main__':unittest.main()
