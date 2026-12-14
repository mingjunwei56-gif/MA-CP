import copy
from pathlib import Path
import sys
import unittest
import torch
from diagnostic_logic import check_reference, diagnose

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'joint_sender_v1'))
from test_joint import fixture
from increment_codec import VariableAccounting
from wire import quantized_roundtrip

torch.set_num_threads(1)


def metrics(ap=.8, dense=False):
    return dict(frames=20, gt_sha256='same', ap30=.9, ap50=.85, ap70=ap,
                mean_application_bytes=100. if dense else 20., mean_feedback_bytes=10., selected_fraction=1. if dense else .1)


class Tests(unittest.TestCase):
    def test_force_open_uses_current_weights_real_quantization_and_preserves_state(self):
        _, models, fa, fb = fixture()
        for model in models.values():
            model.eval()
            with torch.no_grad():
                for sender in model.encoders:
                    sender.content_head.bias.add_(.4)
                    sender.selection_head.weight.zero_()
                    sender.selection_head.bias.fill_(-30.)
                state = copy.deepcopy(model.state_dict())
                model.selection_mode = 'learned'
                sparse = model(fa, fb, torch.eye(4))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(sparse, fb)))
                model.selection_mode = 'dense'
                dense = model(fa, fb, torch.eye(4))
                ledger = copy.deepcopy(model.last_ledger)
                self.assertTrue(all(row['selected'] == row['total'] for row in ledger['scales']))
                summaries = model.receiver_feedback(fb, VariableAccounting())
                expected = []
                for scale, (sender, decoder, feature, local, summary) in enumerate(zip(model.encoders, model.decoders, fa, fb, summaries)):
                    z, _ = sender(feature, summary)
                    received, _ = quantized_roundtrip(z, 'feature', scale, False)
                    expected.append(torch.maximum(local, decoder(received, local)))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, dense)))
                self.assertEqual(ledger['total_application_bytes'], sum(ledger['by_kind'].values()))
                self.assertTrue(all(torch.equal(value, model.state_dict()[key]) for key, value in state.items()))
                model.selection_mode = 'learned'
                repeated = model(fa, fb, torch.eye(4))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(sparse, repeated)))

    def test_dense_can_be_worse_and_signed_differences_still_add_up(self):
        rows = dict(dense_reference=metrics(.81, True), separate_dense=metrics(.78, True),
                    separate_sparse=metrics(.795), shared_dense=metrics(.805, True), shared_sparse=metrics(.79))
        report = diagnose(rows)['architectures']
        self.assertFalse(report['separate']['full_open_improves_ap70'])
        self.assertTrue(report['shared']['full_open_improves_ap70'])
        for row in report.values():
            self.assertAlmostEqual(row['old_dense_minus_joint_dense_pp']+row['joint_dense_minus_sparse_pp'], row['total_drop_vs_old_dense_pp'])
        self.assertTrue(report['separate']['sparse_meets_new_2pp_point_estimate_margin'])
        rows['shared_dense']['selected_fraction'] = .99
        with self.assertRaises(ValueError):
            diagnose(rows)

    def test_old_sparse_and_inputs_must_reproduce(self):
        old = dict(sample_indices=[1, 3], processed_lidar_sha256='input', results={
            'dense_reference': metrics(.81, True), 'separate_0.50': metrics(.794), 'shared_0.50': metrics(.791)})
        rows = dict(dense_reference=metrics(.81, True), separate_sparse=metrics(.794), shared_sparse=metrics(.791))
        self.assertEqual(check_reference(old, rows, [1, 3], 'input'), [])
        self.assertIn('processed_lidar_sha256', check_reference(old, rows, [1, 3], 'bad'))
        rows['separate_sparse']['ap70'] += .001
        self.assertIn('separate_sparse:ap70', check_reference(old, rows, [1, 3], 'input'))


if __name__ == '__main__':
    unittest.main()
