"""Whole non-ego prediction-message erasure; no box byte serialization yet."""
from collections import OrderedDict
import numpy as np


class LateMessageErasure:
    def __init__(self, probability, seed):
        assert 0 <= probability <= 1
        self.probability = probability
        # Separate stream from feature packet loss.
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.sent = 0
        self.lost = 0

    def infer(self, batch, model, dataset):
        outputs = OrderedDict()
        retained = OrderedDict()
        for cav_id, content in batch.items():
            content['_ego_flag'] = cav_id == 'ego'
            prediction = model(content)
            keep = True
            if cav_id != 'ego':
                # Connectivity is held fixed when studying pose estimate errors.
                matrix = content.get('transformation_matrix_clean',content['transformation_matrix'])
                distance = float((matrix[0,3]**2 + matrix[1,3]**2).sqrt().item())
                if distance > dataset.params['comm_range']:
                    keep = False
                else:
                    self.sent += 1
                    if self.rng.random() < self.probability:
                        self.lost += 1
                        keep = False
            if keep:
                retained[cav_id] = content
                outputs[cav_id] = prediction
        assert 'ego' in retained
        pred, score, gt = dataset.post_process(retained, outputs)
        return dict(pred_box_tensor=pred, pred_score=score, gt_box_tensor=gt)
