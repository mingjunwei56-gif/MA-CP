"""Compose unchanged age/pose adapters, with invariants around pose injection."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch


def load_reference(name, folder, file):
    path = Path(__file__).resolve().parent.parent/folder/file
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


age_reference = load_reference('_joint_age_reference', 'age_sensitivity_v1', 'age_dataset.py')
pose_reference = load_reference('_joint_pose_reference', 'pose_sensitivity_v1', 'pose_dataset.py')
AgeDataset = age_reference.AgeDataset
PoseErrorDataset = pose_reference.PoseErrorDataset
common_indices = age_reference.common_indices


def tree_hash(value):
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().contiguous().numpy()
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError('Object arrays cannot be fingerprinted')
            digest.update(str((item.shape, item.dtype)).encode())
            digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            digest.update(b'{')
            for key in sorted(item, key=str):
                digest.update(repr(key).encode())
                visit(item[key])
            digest.update(b'}')
        elif isinstance(item, (list, tuple)):
            digest.update(b'[')
            for part in item:
                visit(part)
            digest.update(b']')
        elif item is None or isinstance(item, (str, int, float, bool, np.generic)):
            digest.update(repr(item).encode())
        else:
            raise TypeError('Unsupported fingerprint value: '+str(type(item)))
    visit(value)
    return digest.hexdigest()


def fixed_inputs(item):
    # Excludes only estimated pose/transforms. True annotations/clean geometry
    # are hashed to verify invariants, never supplied to a correction algorithm.
    names = ('processed_lidar', 'cav_id_list', 'lidar_poses_clean', 'transformation_matrix_clean',
             'object_bbx_center', 'object_bbx_mask', 'object_ids', 'label_dict')
    return {str(key): {name: content[name] for name in names if name in content} for key, content in item.items()}


def topology(item):
    return {str(key): dict(ids=content['cav_id_list'], clean=content['transformation_matrix_clean'])
            for key, content in item.items()}


class AuditedAgeDataset(AgeDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        self.fixed_before = tree_hash(fixed_inputs(item))
        self.links_before = tree_hash(topology(item))
        return item


class JointDataset:
    """Delay observations FIRST, then perturb their reported alignment poses."""
    def __init__(self, base, age, xy, yaw, seed):
        if age not in (0, 1) or xy < 0 or yaw < 0:
            raise ValueError('Invalid controlled condition')
        self.history = AuditedAgeDataset(base, age)
        self.pose = PoseErrorDataset(self.history, xy, yaw, seed)
        self.audit = []

    def __len__(self):
        return len(self.history)

    def __getattr__(self, name):
        return getattr(self.pose, name)

    def __getitem__(self, index):
        item = self.pose[index]
        fixed = tree_hash(fixed_inputs(item))
        links = tree_hash(topology(item))
        if fixed != self.history.fixed_before or links != self.history.links_before:
            raise AssertionError('Pose injection changed voxels/GT/clean geometry/selected links')
        history = self.history.audit[-1]
        noise = self.pose.audit[-1]
        if history['frame'] != index or noise['frame'] != index:
            raise AssertionError('Audit/index mismatch')
        self.audit.append(dict(frame=index, history=history, pose=noise,
            fixed_inputs_sha256=fixed, clean_links_sha256=links))
        return item


def case_plan(settings):
    rows = [dict(name='clean', mode='collaborative', inject=False, age=0, xy=0., yaw=0.),
            dict(name='ego', mode='ego', inject=False, age=0, xy=0., yaw=0.)]
    for age in settings['age_levels_frames']:
        for xy in settings['translation_levels_std_m_per_axis']:
            for yaw in settings['yaw_levels_std_deg']:
                name = 'zero' if age == xy == yaw == 0 else f'age{age}_xy{xy:g}_yaw{yaw:g}'
                rows.append(dict(name=name, mode='collaborative', inject=True, age=age, xy=xy, yaw=yaw))
    return rows
