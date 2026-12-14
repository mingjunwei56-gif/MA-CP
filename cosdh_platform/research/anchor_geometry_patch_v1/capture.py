"""Observe geometry alongside unchanged pilot; reproduce all original samples."""
import argparse
from collections import Counter
from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from geometry_patches import retained_points, make_patches, array_digest, RADIUS_M
from patch_release import HERE, ROOT, sha, verify

PILOT = HERE.parent / 'anchor_reliability_data_v1'


def save(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def reference_check(root):
    result = json.loads((root / 'result.json').read_text(encoding='utf-8'))
    if result['status'] != 'RELIABILITY_SCENE_DATA_PILOT_COMPLETED' or result['training'] or result['AP_evaluated'] or result['official_test_sampled']:
        raise ValueError('Wrong reference pilot/scope')
    required = {'observables.jsonl', 'labels.jsonl', 'observations.zip', 'evaluation_only.zip', 'feature_schema.json', 'plan.json', 'provenance.json'}
    if set(result['files_sha256']) != required: raise ValueError('Wrong reference ledger')
    for name, value in result['files_sha256'].items():
        if sha(root / name) != value: raise ValueError('Reference evidence changed: ' + name)
    # Read only plan/observable metadata here. Offline GT labels are not decoded.
    plan = json.loads((root / 'plan.json').read_text(encoding='utf-8'))
    if plan['conditions'] != ['clean', 'pose_mixture'] or plan['age_frames'] != 0 or plan['official_test_sampled']: raise ValueError('Unexpected reference conditions')
    return result, plan


def compare_archive(old, new):
    checked = 0
    with ZipFile(old) as a, ZipFile(new) as b:
        if set(a.namelist()) != set(b.namelist()) or len(set(a.namelist())) != len(a.namelist()): raise AssertionError('Reference archive members differ')
        for name in a.namelist():
            if name.endswith('.npz'):
                with np.load(BytesIO(a.read(name)), allow_pickle=False) as x, np.load(BytesIO(b.read(name)), allow_pickle=False) as y:
                    if set(x.files) != set(y.files): raise AssertionError('Reference array keys differ')
                    for key in x.files:
                        if x[key].dtype != y[key].dtype or x[key].shape != y[key].shape or x[key].tobytes() != y[key].tobytes():
                            raise AssertionError('Reference array bits differ: ' + name + '/' + key)
            elif a.read(name) != b.read(name): raise AssertionError('Reference packet bytes differ: ' + name)
            checked += 1
    return checked


class Observer:
    def __init__(self, plan, archive):
        self.plan = {(s['official_source'], s['dataset_index']): s for s in plan['samples']}
        if len(self.plan) != len(plan['samples']): raise ValueError('Duplicate planned frame')
        self.archive = archive; self.active = None; self.seen = {}; self.frames = set(); self.records = []; self.counts = Counter()

    def begin(self, source, index, condition):
        if self.active is not None and self.active.get('observed', 0) != self.active.get('n', -1): raise AssertionError('Previous frame incomplete')
        key = (source, index, condition)
        if key in self.frames or condition not in ('clean', 'pose_mixture'): raise AssertionError('Duplicate/unknown observation condition')
        item = self.plan[(source, index)]
        self.active = dict(item=item, condition=condition, key=key, observed=0)

    def voxels(self, ids, vf, vn, vc, voxel_size, bounds):
        if self.active is None: raise AssertionError('No planned frame')
        self.active.update(ids=[str(i) for i in ids], n=len(ids), vf=vf, vn=vn, vc=vc, voxel_size=voxel_size, bounds=bounds)

    def agent(self, base_xy, base_desc, supported):
        a = self.active; agent = a['observed']
        if agent >= a['n']: raise AssertionError('Too many local geometry observations')
        xyz, rows, slots = retained_points(a['vf'], a['vn'], a['vc'], agent, a['voxel_size'], a['bounds'])
        patch = make_patches(xyz, rows, slots, base_xy, supported['base_indices'], base_desc)
        if not np.array_equal(patch['anchor_xy'][patch['supported_indices']], supported['original_xy']): raise AssertionError('Observer changed supported XY')
        if not np.array_equal(patch['semantic_descriptors'][patch['supported_indices']], supported['descriptors']): raise AssertionError('Observer changed supported descriptors')
        item = a['item']; identity = [item['official_source'], item['scene_id'], item['dataset_index'], a['ids'][agent]]
        import hashlib
        record_id = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]; digest = array_digest(patch)
        if a['condition'] == 'clean':
            if record_id in self.seen: raise AssertionError('Duplicate local agent-frame')
            self.seen[record_id] = digest
            stream = BytesIO(); np.savez_compressed(stream, **patch); self.archive.writestr(record_id + '.npz', stream.getvalue())
            self.records.append(dict(record_id=record_id, metadata=dict(item, agent_id=a['ids'][agent], is_ego=agent == 0),
                arrays_sha256=digest, original_retained_points=len(xyz), stored_unique_points=len(patch['xyz']),
                base_anchors=len(base_xy), supported_anchors=len(supported['base_indices']), memberships=len(patch['patch_indices']),
                empty_patches=int(np.sum(np.diff(patch['patch_indptr']) == 0))))
        elif self.seen.get(record_id) != digest: raise AssertionError('Clean/noisy local geometry differs')
        self.counts[(item['role'], a['condition'], 'agent_frames')] += 1
        a['observed'] += 1
        if a['observed'] == a['n']:
            self.frames.add(a['key']); self.counts[(item['role'], a['condition'], 'base_frames')] += 1
            for name in ('vf', 'vn', 'vc'): del a[name]

    def finish(self, plan):
        expected = {(s['official_source'], s['dataset_index'], c) for s in plan['samples'] for c in plan['conditions']}
        if self.frames != expected: raise AssertionError('Geometry frame coverage differs from original plan')


def instrument_api(original_api, observer, restorations):
    api = original_api(); dataset_class = api.DiagnosticDataset; old_extract = api.pilot.extract; old_ground = api.positions.ground
    class ObservedDataset(dataset_class):
        def __init__(self, base, settings):
            super().__init__(base, settings); self.capture_source = Path(base.root_dir).name
            self.capture_bounds = list(base.params['model']['args']['lidar_range'])
        def __getitem__(self, index):
            condition = 'clean' if self.pose.position_std == self.pose.yaw_std == 0 else 'pose_mixture'
            observer.begin(self.capture_source, index, condition); observer.active['bounds'] = self.capture_bounds
            return super().__getitem__(index)
    def observed_extract(model, batch):
        ego = batch['ego']; vox = ego['processed_lidar']
        vf, vn, vc = [vox[k].detach().cpu().numpy().copy() for k in ('voxel_features', 'voxel_num_points', 'voxel_coords')]
        observer.voxels(ego['cav_id_list'], vf, vn, vc, model.voxel_size, observer.active['bounds'])
        return old_extract(model, batch)
    def observed_ground(*a, **kw):
        supported = old_ground(*a, **kw); observer.agent(a[0], a[1], supported); return supported
    api.DiagnosticDataset = ObservedDataset; api.pilot.extract = observed_extract; api.positions.ground = observed_ground
    restorations.extend([(api.pilot, 'extract', old_extract), (api.positions, 'ground', old_ground)])
    return api


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run', type=Path, default=PILOT / 'runs/pilot_20261207_061436')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0':
        os.execve(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:]], dict(os.environ, PYTHONHASHSEED='0'))
    release = verify(); reference = args.reference_run.resolve(); source_result, plan = reference_check(reference)
    source_hashes = {f.name: sha(f) for f in reference.iterdir() if f.is_file()}
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', 'GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7')
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Geometry capture requires server CUDA; no output/model created')
    sys.path.insert(0, str(PILOT))
    import collect_samples as original
    if original.HERE != PILOT or original.ROOT != ROOT: raise RuntimeError('Wrong original pilot module')
    out = (args.output_dir or HERE / 'runs' / ('capture_' + datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out == reference or reference in out.parents: raise ValueError('Output must be outside source run')
    out.mkdir(parents=True, exist_ok=False)
    original_api = original.reference_api
    restorations = []
    with ZipFile(out / 'geometry_patches.zip', 'x', compression=ZIP_STORED) as archive:
        observer = Observer(plan, archive)
        def observed_api():
            return instrument_api(original_api, observer, restorations)
        original.reference_api = observed_api
        argv = sys.argv[:]
        try:
            sys.argv = [str(PILOT / 'collect_samples.py'), '--task', 'collect', '--dataset-root', plan['dataset_root'], '--output-dir', str(out / 'reproduced_pilot')]
            original.main()
        finally:
            sys.argv = argv; original.reference_api = original_api
            for module, name, value in restorations: setattr(module, name, value)
        observer.finish(plan)
    reproduced = out / 'reproduced_pilot'
    for name in ('plan.json', 'observables.jsonl', 'labels.jsonl', 'feature_schema.json', 'provenance.json'):
        if (reference / name).read_bytes() != (reproduced / name).read_bytes(): raise AssertionError('Original pilot bytes differ: ' + name)
    checks = {name: compare_archive(reference / name, reproduced / name) for name in ('observations.zip', 'evaluation_only.zip')}
    reproduced_result = json.loads((reproduced / 'result.json').read_text(encoding='utf-8'))
    for key, value in source_result.items():
        if key != 'files_sha256' and reproduced_result[key] != value: raise AssertionError('Original result differs: ' + key)
    if len(observer.records) != plan['base_frames'] + source_result['sample_count'] // 2: raise AssertionError('Local geometry count differs')
    if source_hashes != {f.name: sha(f) for f in reference.iterdir() if f.is_file()}: raise AssertionError('Reference evidence changed')
    if verify() != release: raise AssertionError('Capture source changed')
    with (out / 'geometry_index.jsonl').open('x', encoding='utf-8') as f:
        for record in observer.records: f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    report = dict(status='ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED', base_frames=plan['base_frames'], observation_passes=len(observer.frames),
        unique_local_agent_frames=len(observer.records), reproduced_remote_samples=source_result['sample_count'], clean_noisy_geometry_bitwise=True,
        original_observables_labels_packets_bitwise=True, archive_checks=checks, source_input_sha256=source_hashes, source_sha256=release,
        counts={'/'.join(k): v for k, v in observer.counts.items()}, capture_radius_m=RADIUS_M,
        original_retained_points=sum(r['original_retained_points'] for r in observer.records), stored_unique_points=sum(r['stored_unique_points'] for r in observer.records),
        empty_patches=sum(r['empty_patches'] for r in observer.records), total_patches=sum(r['base_anchors'] for r in observer.records),
        files_sha256={n: sha(out / n) for n in ('geometry_patches.zip', 'geometry_index.jsonl')},
        training=False, AP_evaluated=False, new_summary_transmitted=False,
        scope='Offline local geometry diagnostic only. Actual retained voxel XYZ, not complete raw PCD. All original BEV candidates and supported subset retained. Geometry built without true transforms, object labels, velocity or future observations. No claim of physical correspondence, improved registration/AP or on-air cost. Shared biases remain unidentifiable from residual alone. All scenes are already explored, not untouched validation.')
    save(out / 'result.json', report)
    print(report['status'], 'base_frames:', report['base_frames'], 'local_agent_frames:', report['unique_local_agent_frames'], 'remote_samples_bitwise:', report['reproduced_remote_samples'])
    print('clean_noisy_geometry_bitwise:', report['clean_noisy_geometry_bitwise'], 'empty/total_patches:', report['empty_patches'], report['total_patches'])
    print('full_result:', out / 'result.json')


if __name__ == '__main__': main()
