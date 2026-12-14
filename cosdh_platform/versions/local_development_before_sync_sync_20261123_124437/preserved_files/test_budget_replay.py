import unittest
from replay_incremental_budget import schedule


class ReplayTests(unittest.TestCase):
    def test_same_demand_smaller_messages_and_route_ack(self):
        records=[dict(scene='0',scene_frame=i,frame=i,sender='a',receiver='b',scale=0,
                      version=i,data_bytes=100,masked_full_reference_bytes=1000) for i in range(3)]
        inc=schedule(records,'incremental',1,1,2,1200)
        full=schedule(records,'full',1,1,2,1200)
        self.assertGreater(sum(r['on_time'] for r in inc),sum(r['on_time'] for r in full))
        self.assertGreaterEqual(full[1]['completed_ms']-full[0]['completed_ms'],8)


if __name__=='__main__':unittest.main(verbosity=2)
