"""Frozen-coordinate semantic/support/shape comparison on captured local patches."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile
import numpy as np

from shape_match import descriptors, encode_aux, decode_aux, register_fixed, SETTINGS
from analysis_release import HERE, verify, sha
sys.path.insert(0, str(HERE.parent))
from geometry_patches import array_digest
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH / 'anchor_reliability_data_v1/analysis_v1'))
from analyze import load_run, ROLES, CONDITIONS, CLASSES
sys.path.insert(0, str(RESEARCH / 'anchor_reliability_data_v1'))
from sample_schema import pose_error, outcome
from anchors import encode_summary, decode_summary, encode_correction, decode_correction, _unpack
from registration import matrix, project


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_patch(p):
    required = {'xyz', 'voxel_rows', 'point_slots', 'anchor_xy', 'semantic_descriptors', 'supported_indices', 'patch_indptr', 'patch_indices', 'radius_m', 'original_retained_point_count'}
    if set(p) != required or float(p['radius_m']) != SETTINGS['radius_m']: raise ValueError('Unexpected geometry fields/radius')
    xyz, xy, d = p['xyz'], p['anchor_xy'], p['semantic_descriptors']; n = len(xy)
    if xyz.shape != (len(xyz), 3) or xy.shape != (n, 2) or d.shape != (n, 16) or n > 128: raise ValueError('Invalid geometry shape')
    if any(not np.isfinite(a).all() for a in (xyz, xy, d)): raise ValueError('Nonfinite geometry')
    for k in ('voxel_rows', 'point_slots'):
        if p[k].shape != (len(xyz),) or p[k].dtype.kind not in 'iu' or np.any(p[k] < 0): raise ValueError('Invalid point provenance')
    ptr, idx, keep = p['patch_indptr'], p['patch_indices'], p['supported_indices']
    if any(a.ndim != 1 or a.dtype.kind not in 'iu' for a in (ptr, idx, keep)): raise ValueError('Invalid geometry index')
    if len(ptr) != n+1 or ptr[0] != 0 or ptr[-1] != len(idx) or np.any(np.diff(ptr) < 0): raise ValueError('Invalid patch CSR')
    if np.any((idx < 0) | (idx >= len(xyz))) or np.any((keep < 0) | (keep >= n)) or len(set(keep.tolist())) != len(keep): raise ValueError('Geometry index outside arrays')
    for i in range(n):
        if np.any(np.linalg.norm(xyz[idx[ptr[i]:ptr[i+1]], :2] - xy[i], axis=1) > SETTINGS['radius_m'] + 1e-6): raise ValueError('Point outside recorded patch')
    return n, int(np.sum(np.diff(ptr) == 0))


def load_geometry(root, report):
    if set(report['files_sha256']) != {'geometry_patches.zip', 'geometry_index.jsonl'}: raise ValueError('Unexpected capture ledger')
    for name, value in report['files_sha256'].items():
        if sha(root / name) != value: raise ValueError('Capture hash mismatch: ' + name)
    records = [json.loads(s) for s in (root / 'geometry_index.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    if len(records) != report['unique_local_agent_frames'] or len({r['record_id'] for r in records}) != len(records): raise ValueError('Capture record count/IDs differ')
    lookup = {}; anchors = empty = valid_count = 0
    with ZipFile(root / 'geometry_patches.zip') as archive:
        names = archive.namelist()
        if len(names) != len(records) or set(names) != {r['record_id']+'.npz' for r in records}: raise ValueError('Geometry archive members differ')
        for record in records:
            with np.load(BytesIO(archive.read(record['record_id']+'.npz')), allow_pickle=False) as a: patch = {k: a[k] for k in a.files}
            if array_digest(patch) != record['arrays_sha256']: raise ValueError('Geometry array hash mismatch')
            count, zeros = validate_patch(patch); anchors += count; empty += zeros
            if count != record['base_anchors'] or zeros != record['empty_patches'] or len(patch['xyz']) != record['stored_unique_points']: raise ValueError('Geometry count differs')
            probability, valid = descriptors(patch); valid_count += int(valid.sum()); keep = patch['supported_indices']
            m = record['metadata']; key = (m['official_source'], m['scene_id'], m['dataset_index'], m['agent_id'])
            if key in lookup: raise ValueError('Duplicate local geometry route')
            lookup[key] = dict(xy=patch['anchor_xy'][keep].copy(), desc=patch['semantic_descriptors'][keep].copy(), probability=probability, valid=valid, metadata=m)
    if anchors != report['total_patches'] or empty != report['empty_patches']: raise ValueError('Total capture patches differ')
    return lookup, dict(local_agent_frames=len(records), all_patches=anchors, empty_patches=empty, shape_valid_supported_anchors=valid_count)


def verify_local_arrays(source, receiver, old, summary, meta):
    if not np.array_equal(source['xy'], old['source_xy']) or not np.array_equal(source['desc'], old['source_desc']): raise AssertionError('Source anchors differ from original')
    packet = encode_summary(receiver['xy'], receiver['desc'], receiver_id=meta['receiver_id'], frame=meta['frame'], time_ms=meta['time_ms'], feature_id=meta['feature_id'])
    if packet != summary: raise AssertionError('Receiver geometry/semantic arrays do not reproduce original summary')
    _, xy, desc = decode_summary(summary, receiver_id=meta['receiver_id'], frame=meta['frame'], feature_id=meta['feature_id'])
    if not np.array_equal(xy, old['receiver_xy']) or not np.allclose(desc, old['receiver_desc'], atol=2e-15, rtol=2e-15): raise AssertionError('Original decoded summary differs')


def summarize(records):
    groups = {}
    for role in ROLES:
        for condition in CONDITIONS:
            selected = [r for r in records if r['metadata']['role'] == role and r['condition'] == condition]
            modes = {}
            for mode in ('identity', 'original', 'support', 'shape'):
                values = [r['modes'][mode] for r in selected]
                if not values: continue
                accepted = [v for v in values if v['accepted']]; by_scene = defaultdict(list)
                distances = [d for v in values for d in v.get('true_transform_pair_distance_m', [])]
                for r in selected: by_scene[r['metadata']['scene_id']].append(r['modes'][mode])
                labels = Counter(v['outcome']['dominance'] for v in accepted)
                modes[mode] = dict(samples=len(values), accepted=len(accepted), accepted_labels={k: labels[k] for k in CLASSES[:-1]},
                    mean_xy_m=statistics.mean(v['error']['xy_m'] for v in values), mean_yaw_deg=statistics.mean(v['error']['yaw_deg'] for v in values),
                    mean_matches=statistics.mean(v['matches'] for v in values), mean_application_bytes=statistics.mean(v['application_bytes'] for v in values),
                    total_aux_bytes=sum(v['aux_bytes'] for v in values),
                    matched_pair_clean_distance_proxy=dict(count=len(distances), mean=statistics.mean(distances) if distances else None, p50=statistics.median(distances) if distances else None),
                    scene_means={s: dict(xy_m=statistics.mean(v['error']['xy_m'] for v in vs), yaw_deg=statistics.mean(v['error']['yaw_deg'] for v in vs)) for s, vs in by_scene.items()})
            groups[role+'/'+condition] = modes
    return groups


def analyze(root, progress=False):
    root = Path(root).resolve(); capture = read(root / 'result.json')
    if capture['status'] != 'ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED' or not capture['clean_noisy_geometry_bitwise'] or not capture['original_observables_labels_packets_bitwise']: raise ValueError('Unverified capture')
    if capture['training'] or capture['AP_evaluated'] or capture['new_summary_transmitted']: raise ValueError('Unexpected capture scope')
    lookup, coverage = load_geometry(root, capture)
    reference = root / 'reproduced_pilot'; rows, pilot, schema = load_run(reference)
    if len(rows) != capture['reproduced_remote_samples'] or pilot['base_frames'] != capture['base_frames']: raise ValueError('Capture/pilot count differs')
    evidence_hashes = {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file()}
    records = []
    with ZipFile(reference / 'observations.zip') as observations, ZipFile(reference / 'evaluation_only.zip') as evaluations:
        for number, row in enumerate(rows, 1):
            sample_id, m = row['sample_id'], row['metadata']; basekey = (m['official_source'], m['scene_id'], m['dataset_index'])
            source = lookup[basekey+(m['sender_id'],)]; receiver = lookup[basekey+(m['receiver_id'],)]
            with np.load(BytesIO(observations.read(sample_id+'.npz')), allow_pickle=False) as a: old = {k: a[k] for k in a.files}
            summary = observations.read(sample_id+'_summary.bin'); meta, unused = _unpack(summary, b'AS01')
            verify_local_arrays(source, receiver, old, summary, meta)
            sx, sd, tx, td, initial = (old[k] for k in ('source_xy', 'source_desc', 'receiver_xy', 'receiver_desc', 'initial'))
            pending = {}
            for mode in ('original', 'support', 'shape'):
                aux = b''; target_probability = None; target_valid = receiver['valid']
                if mode != 'original':
                    aux = encode_aux(summary, receiver['probability'], receiver['valid'], mode)
                    target_probability, target_valid = decode_aux(aux, summary, mode, len(tx))
                audit, pairs = register_fixed(sx, sd, tx, td, initial, source['probability'], target_probability, source['valid'], target_valid, mode, 303+m['dataset_index'])
                dependency = summary+aux
                correction = encode_correction(audit['delta'], dependency, sender_id=m['sender_id'], receiver_id=m['receiver_id'], frame=m['dataset_index'])
                delta = decode_correction(correction, dependency, sender_id=m['sender_id'], receiver_id=m['receiver_id'], frame=m['dataset_index'])
                if mode == 'original':
                    if not np.array_equal(pairs, old['matches']) or correction != observations.read(sample_id+'_applied.bin'): raise AssertionError('Original baseline matches/packet not bitwise reproduced')
                    if audit['accepted'] != bool(row['features']['original_gate_accepted']): raise AssertionError('Original acceptance differs')
                pending[mode] = dict(audit=audit, pairs=pairs, transform=matrix(delta)@initial, aux_bytes=len(aux), application_bytes=len(summary)+len(aux)+len(correction))
            # Truth enters offline evaluation only after all match/correction decisions.
            with np.load(BytesIO(evaluations.read(sample_id+'.npz')), allow_pickle=False) as a: truth = a['clean_transform'].copy()
            before = pose_error(initial, truth); modes = {}
            for mode, value in pending.items():
                error = pose_error(value['transform'], truth); pairs = value['pairs']
                distance = np.linalg.norm(project(sx[pairs[:, 0]], truth)-tx[pairs[:, 1]], axis=1) if len(pairs) else np.empty(0)
                modes[mode] = dict(accepted=value['audit']['accepted'], reason=value['audit']['reason'], matches=len(pairs), inliers=value['audit']['inliers'],
                    match_indices=pairs.tolist(), error=error, outcome=outcome(before, error), aux_bytes=value['aux_bytes'], application_bytes=value['application_bytes'],
                    true_transform_pair_distance_m=distance.tolist())
            identity_packet = encode_correction([0.,0.,0.], summary, sender_id=m['sender_id'], receiver_id=m['receiver_id'], frame=m['dataset_index'])
            modes['identity'] = dict(accepted=False, matches=0, error=before, outcome=outcome(before,before), aux_bytes=0, application_bytes=len(summary)+len(identity_packet))
            if any(abs(modes['original']['error'][k] - row['labels']['original_applied_error'][k]) > 1e-10 for k in ('xy_m','yaw_deg')): raise AssertionError('Original offline errors differ')
            records.append(dict(sample_id=sample_id, metadata=m, condition=row['condition'], modes=modes))
            if progress and number % 25 == 0: print('Shape comparison:', number, '/', len(rows), flush=True)
    if evidence_hashes != {str(p.relative_to(root)): sha(p) for p in root.rglob('*') if p.is_file()}: raise AssertionError('Source evidence changed')
    return dict(status='LOCAL_SHAPE_MATCH_COMPARISON_COMPLETED', samples=len(rows), groups=summarize(records), coverage=coverage,
        settings=SETTINGS, source_input_sha256=evidence_hashes, original_bitwise_verified_samples=len(rows), training=False, AP_evaluated=False,
        scope='Exploratory fixed geometry diagnostic on already-used scenes. Coordinates/semantic gate/RANSAC unchanged; support control separates point-count filtering from shape ranking. Truth only evaluates saved decisions. True-transform pair distance is NOT physical correspondence accuracy. Application bytes include unicast summary+auxiliary+correction only, not sessions/ACK/radio/feature payload. No parameter sweep or calibrated confidence.'), records


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--input-capture', type=Path, required=True); parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(); release = verify()
    root = args.input_capture.resolve(); out = (args.output_dir or HERE / 'runs' / ('comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if out.exists(): raise FileExistsError(out)
    if out == root or root in out.parents: raise ValueError('Output must be outside source evidence')
    result, records = analyze(root, progress=True); result['source_sha256'] = release; result['input_capture'] = str(root)
    if verify() != release: raise AssertionError('Analysis source changed')
    out.mkdir(parents=True, exist_ok=False)
    (out/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    with (out/'decisions.jsonl').open('x', encoding='utf-8') as f:
        for record in records: f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    lines = ['局部形状辅助匹配固定对照：无训练，无参数扫描，无AP。', '均值统计包含未接受校正的回退样本；identity也按同摘要/恒等校正协议计费，不是零通信架构。', '']
    for group, modes in result['groups'].items():
        for mode, v in modes.items(): lines.append(f"{group}/{mode}: accepted={v['accepted']}/{v['samples']} xy_m={v['mean_xy_m']:.6f} yaw_deg={v['mean_yaw_deg']:.6f} bytes={v['mean_application_bytes']:.1f} matches={v['mean_matches']:.2f} accepted_labels={v['accepted_labels']}")
        print(group, 'XY original/support/shape:', *(round(modes[k]['mean_xy_m'],6) for k in ('original','support','shape')),
            'yaw:', *(round(modes[k]['mean_yaw_deg'],6) for k in ('original','support','shape')),
            'shape_accepted/harm:', modes['shape']['accepted'], modes['shape']['accepted_labels']['joint_harm'],
            'extra_feedback_bytes:', round(modes['shape']['total_aux_bytes']/modes['shape']['samples'],1))
    lines += ['', result['scope']]
    (out/'comparison.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(result['status'], 'samples:', result['samples'], 'original_bitwise_verified:', result['original_bitwise_verified_samples'])
    print('full_result:', out/'result.json')


if __name__ == '__main__': main()
