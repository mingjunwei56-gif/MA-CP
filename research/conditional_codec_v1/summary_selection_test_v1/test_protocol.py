import copy
from pathlib import Path
import sys
import unittest
import torch

from protocol import assess, CASES, MARGIN_PP
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'selector_ablation_v1'))
from control_codec import SenderOnlyPolicyCodec
from test_increment import fixture
torch.set_num_threads(1)


def rows(ap=.805, size=70.):
    return dict(dense_conditional=dict(frames=10, gt_sha256='same', ap70=.81, mean_application_bytes=100.),
                summary_selection=dict(frames=10, gt_sha256='same', ap70=ap, mean_application_bytes=size),
                policy_without_summary=dict(frames=10, gt_sha256='same', ap70=.806, mean_application_bytes=60.))


class Tests(unittest.TestCase):
    def test_one_percentage_point_is_not_one_relative_percent(self):
        result = assess(rows(ap=.80))
        self.assertEqual(MARGIN_PP, 1.)
        self.assertEqual(result['vs_dense']['summary_selection']['status'], 'MEETS_ENGINEERING_CRITERION')
        self.assertEqual(assess(rows(ap=.799))['vs_dense']['summary_selection']['status'], 'DOES_NOT_MEET_ENGINEERING_CRITERION')

    def test_saving_and_accuracy_both_required_without_hiding_failure(self):
        self.assertEqual(assess(rows(size=100.))['vs_dense']['summary_selection']['status'], 'DOES_NOT_MEET_ENGINEERING_CRITERION')
        result = assess(rows())
        self.assertEqual(result['observed_point_relationship'], 'CONTROL_POINT_DOMINATES')
        self.assertEqual(result['vs_dense']['summary_selection']['status'], 'MEETS_ENGINEERING_CRITERION')

    def test_smoke_and_mismatched_samples_cannot_claim_success(self):
        self.assertEqual(assess(rows(), complete=False)['vs_dense']['summary_selection']['status'], 'SMOKE_ONLY')
        bad = rows()
        bad['summary_selection']['gt_sha256'] = 'different'
        with self.assertRaises(ValueError):
            assess(bad)
        bad = rows(ap=float('nan'))
        with self.assertRaises(ValueError):
            assess(bad)

    def test_locked_cases_use_same_inputs_charge_feedback_and_keep_weights(self):
        original, summary, fa, fb = fixture()
        summary.eval()
        control = SenderOnlyPolicyCodec(summary.cfg, dict(summary.settings)).eval()
        control.load_state_dict(summary.state_dict())
        codecs = {'summary': summary, 'control': control}
        before = {name: copy.deepcopy(codec.state_dict()) for name, codec in codecs.items()}
        ledgers = {}
        with torch.no_grad():
            expected = original(fa, fb, torch.eye(4))
            for name, mode, threshold in CASES:
                codec = codecs['control' if name == 'policy_without_summary' else 'summary']
                codec.selection_mode = mode
                codec.settings['threshold'] = .5 if threshold is None else threshold
                output = codec(fa, fb, torch.eye(4))
                if mode == 'dense':
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, output)))
                ledgers[name] = copy.deepcopy(codec.last_ledger)
        feedback = [ledger['by_kind']['summary'] for ledger in ledgers.values()]
        self.assertTrue(all(x == feedback[0] and x > 0 for x in feedback))
        for ledger in ledgers.values():
            self.assertEqual(ledger['total_application_bytes'], sum(ledger['by_kind'].values()))
        for name, state in before.items():
            self.assertTrue(all(torch.equal(value, codecs[name].state_dict()[key]) for key, value in state.items()))


if __name__ == '__main__':
    unittest.main()
