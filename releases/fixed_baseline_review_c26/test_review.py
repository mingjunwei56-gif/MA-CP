import copy
import unittest
from review_results import check_fixed

class FixedEvidenceTests(unittest.TestCase):
    def base(self):
        return dict(completed_frames=10,epoch=26,gt_sha256='gt',config_sha256='cfg',checkpoint_sha256='weights',
            upstream_source_sha256={'model':'hash'},imported_sources={'codec':'hash'},
            arguments=dict(frame_period_ms=100,deadline_ms=100,retry_timeout_ms=100,max_attempts=3,udp_datagram_bytes=1200),
            prediction_verified_frames=10,prediction_max_abs_difference=0.)
    def test_fixed_evidence_accepts_changed_ap_but_not_changed_baseline(self):
        a=self.base();b=copy.deepcopy(a);a['ap70']=.9;b['ap70']=.7
        check_fixed([a,b])
        b['checkpoint_sha256']='different'
        with self.assertRaises(ValueError):check_fixed([a,b])
    def test_deadline_change_rejected(self):
        a=self.base();b=copy.deepcopy(a);b['arguments']['deadline_ms']=200
        with self.assertRaises(ValueError):check_fixed([a,b])

if __name__=='__main__':unittest.main()
