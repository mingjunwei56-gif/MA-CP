import json
from pathlib import Path
import unittest
from lookup_reference import lookup


class LookupTests(unittest.TestCase):
    def test_sample_floor_and_edges(self):
        c=dict(sinr_db=[1,2,3],cbler=[.9,.4,.01])
        self.assertEqual(lookup(c,0),(1.,'below_reference_grid'))
        self.assertEqual(lookup(c,1.99),(.9,'sample_floor'))
        self.assertEqual(lookup(c,2),(.4,'sample_floor'))
        self.assertEqual(lookup(c,4),(0.,'above_reference_grid'))
    def test_extracted_tables_and_known_source_points(self):
        table=json.loads(Path(__file__).with_name('curves.json').read_text())
        keys=set()
        for c in table['curves']:
            key=(c['bg'],c['mcs'],c['cb_size_bits']);self.assertNotIn(key,keys);keys.add(key)
            self.assertEqual(len(c['sinr_db']),len(c['cbler']))
        c=next(c for c in table['curves'] if (c['bg'],c['mcs'],c['cb_size_bits'])==(1,10,3840))
        self.assertEqual(lookup(c,6.4076),(.0808,'sample_floor'))
        with self.assertRaises(ValueError):lookup(c,float('nan'))


if __name__=='__main__':unittest.main()
