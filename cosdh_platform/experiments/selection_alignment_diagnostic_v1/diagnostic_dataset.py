"""Snapshot historical clean transforms before the unchanged pose adapter."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'joint_spatiotemporal_v1'))
from joint_dataset import JointDataset, AuditedAgeDataset, PoseErrorDataset


class SnapshotAgeDataset(AuditedAgeDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        # These exact original matrices avoid recomputing from rounded collated
        # poses. No clean object position, object ID or velocity is exported.
        self.snapshot = {key: dict(pairwise_t_matrix=content['pairwise_t_matrix'].copy(),
            transformation_matrix=content['transformation_matrix'].copy(),
            cav_id_list=list(content['cav_id_list'])) for key, content in item.items()}
        return item


class DiagnosticDataset(JointDataset):
    def __init__(self, base, settings):
        self.history = SnapshotAgeDataset(base, settings['age_frames'])
        self.pose = PoseErrorDataset(self.history, settings['xy_std_m_per_axis'], settings['yaw_std_deg'], settings['seed'])
        self.audit = []

    @property
    def clean_snapshot(self):
        return self.history.snapshot
