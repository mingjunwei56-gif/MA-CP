import json
from pathlib import Path
import unittest
from evaluate_profile import evaluate


class ProfileTests(unittest.TestCase):
    def test_conditions_are_assumptions_not_relabelled_measurements(self):
        profile=json.loads(Path(__file__).with_name('profile.json').read_text())
        row=dict(frame=0,scene='fixture',sender='a',receiver='b',timestamp_key='id',
            lidar_origin_distance_m=50.,channel_condition='unknown')
        values=evaluate([row],profile)
        self.assertEqual(len(values),2)
        self.assertTrue(all(r['original_channel_condition']=='unknown' for r in values))
        self.assertGreater(values[1]['pathloss_db'],values[0]['pathloss_db'])
        self.assertEqual(row['channel_condition'],'unknown')
        self.assertFalse(profile['deployment_calibrated'])


if __name__=='__main__':unittest.main()
