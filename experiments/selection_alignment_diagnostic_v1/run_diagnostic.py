"""Stage-specific pose-oracle diagnosis on one completed joint-error condition."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_STORED

from diagnostic_release import HERE, PARENT, read, save, sha, verify
from diagnostic_logic import check_references, summarize


def prediction_arrays(result):
    import numpy as np
    pred, score, gt = (result[key] for key in ('pred_box_tensor', 'pred_score', 'gt_box_tensor'))
    return dict(pred_boxes=np.empty((0, 8, 3), dtype=np.float32) if pred is None else pred.detach().cpu().numpy(),
        pred_scores=np.empty((0,), dtype=np.float32) if score is None else score.detach().cpu().numpy(),
        gt_boxes=gt.detach().cpu().contiguous().numpy())


def compare_arrays(first, second, context):
    import numpy as np
    if set(first) != set(second):
        raise AssertionError('Prediction fields differ: '+context)
    for key in first:
        a, b = first[key], second[key]
        if a.dtype != b.dtype or not np.array_equal(a, b):
            raise AssertionError(f'Bitwise prediction mismatch: {context}:{key}; shapes={a.shape},{b.shape}')


def load_prediction(archive, position):
    import numpy as np
    with np.load(BytesIO(archive.read(f'{position:06d}.npz')), allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def write_prediction(archive, position, values):
    import numpy as np
    stream = BytesIO()
    np.savez_compressed(stream, **values)
    archive.writestr(f'{position:06d}.npz', stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('plan', 'smoke', 'evaluate'), default='plan')
    parser.add_argument('--source-run', type=Path, default=PARENT/'runs/full_20261206_212103')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    manifest = verify()
    settings = read(HERE/'settings.json')
    if args.task == 'plan':
        print('Fixed original CoSDH, age1/xy0.2m/yaw0.5deg/seed303. Offline historical-pose oracle only.')
        print('Modes:', settings['modes'])
        print('No training. Identity and all-clean routing must match original forward; previous per-frame ZIPs checked.')
        return
    # Hash randomization is fixed before importing/constructing any dataset.
    if os.environ.get('PYTHONHASHSEED') != '0':
        environment = dict(os.environ, PYTHONHASHSEED='0')
        os.execve(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:]], environment)
    os.environ['CUDA_VISIBLE_DEVICES'] = 'GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7'
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(PARENT))
    from release import check_baseline, source_hashes
    from joint_dataset import common_indices, tree_hash
    from evaluate import seed_data
    from diagnostic_dataset import DiagnosticDataset
    from geometry_intervention import GeometryIntervention, compare_masks
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    if not torch.cuda.is_available():
        raise RuntimeError('Run real-data diagnosis on the server CUDA environment')
    source = args.source_run.resolve()
    prior = read(source/'partial_results.json')
    prior_suite, prior_plan = read(source/'suite_result.json'), read(source/'plan.json')
    if prior_suite['status'] != 'JOINT_SPATIOTEMPORAL_FULL_OK' or prior_suite['prior_age_reference']['status'] != 'MATCHED':
        raise ValueError('Completed matched original joint baseline required')
    if prior_plan['release_sha256'] != read(PARENT/'manifest.json'):
        raise ValueError('Joint baseline release differs')
    expected_condition = dict(name='age1_xy0.2_yaw0.5', mode='collaborative', inject=True, age=1, xy=.2, yaw=.5)
    if prior[expected_condition['name']]['condition'] != expected_condition:
        raise ValueError('Unexpected reference condition')
    parent_case = source/expected_condition['name']
    age_case = source/'age1_xy0_yaw0'
    prior_audits = [json.loads(line) for line in (parent_case/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    prior_indices = read(parent_case/'frame_indices.json')
    immutable_paths = [source/'partial_results.json', source/'suite_result.json', source/'plan.json',
        parent_case/'frames.jsonl', parent_case/'frame_indices.json', parent_case/'predictions.zip', age_case/'predictions.zip']
    immutable = {str(path): sha(path) for path in immutable_paths}
    upstream = (HERE.parents[2]/'CoSDH-main').resolve()
    model_dir = upstream/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    baseline = check_baseline(model_dir)
    if baseline != prior_plan['baseline']:
        raise ValueError('Baseline files differ from completed run')
    original_sources = source_hashes(upstream)
    sys.path.insert(0, str(upstream))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils, inference_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.utils import eval_utils
    from opencood.utils.transformation_utils import normalize_pairwise_tfm
    options = argparse.Namespace(model_dir=str(model_dir))
    cfg = load_yaml(None, options)
    for key in ('root_dir', 'validate_dir', 'test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():
            cfg[key] = str(upstream/cfg[key])
    cfg['validate_dir'] = cfg['test_dir']
    cfg['fusion']['core_method'] = 'intermediatelate'
    if cfg.get('noise_setting', {}).get('add_noise', False) or 'box_align' in cfg:
        raise ValueError('Original noise/correction must be disabled')
    model = train_utils.create_model(cfg)
    state = torch.load(model_dir/'net_epoch26.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    seed_data(settings['seed'])
    base = build_dataset(cfg, visualize=True, train=False)
    dataset = DiagnosticDataset(base, settings)
    indices = common_indices(base.len_record, settings['common_history_margin'])
    if indices != prior_indices or len(indices) != settings['expected_full_frames'] or len(prior_audits) != len(indices):
        raise ValueError('Common frame set differs from completed reference')
    if args.task == 'smoke':
        indices = indices[:settings['smoke_frames']]
    loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=0,
                        collate_fn=dataset.collate_batch_test, shuffle=False)
    adapter = GeometryIntervention(model, normalize_pairwise_tfm)
    modes = settings['modes']
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE/'runs'/f'{args.task}_{stamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/'provenance.json', dict(settings=settings, source_run=str(source), split='test', training=False,
        release_sha256=manifest, source_evidence_sha256=immutable, original_source_sha256=original_sources,
        baseline=baseline, oracle_scope='Only pre-noise historical pairwise/late transforms. No object GT/IDs/velocities or future observation used for intervention.',
        grouping='Selection factor: confidence and valid-area warps. Alignment factor: intermediate feature warp AND late-box transform. All modes retain original age1 observations.'))
    save(out/'frame_indices.json', indices)
    stats = {mode: {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)} for mode in modes}
    totals = {mode: dict(selected=0, cells=0, flipped=0, intersection=0, union=0) for mode in modes}
    input_hash, links_hash, gt_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    identity_verified = oracle_verified = previous_joint_verified = previous_age_verified = 0
    with torch.no_grad(), ExitStack() as stack:
        log = stack.enter_context((out/'frames.jsonl').open('w', encoding='utf-8'))
        source_joint = stack.enter_context(ZipFile(parent_case/'predictions.zip'))
        source_age = stack.enter_context(ZipFile(age_case/'predictions.zip'))
        archives = {}
        for mode in modes:
            folder = out/mode
            folder.mkdir()
            archives[mode] = stack.enter_context(ZipFile(folder/'predictions.zip', 'x', compression=ZIP_STORED, allowZip64=True))
        for position, raw in enumerate(loader):
            if raw is None:
                raise AssertionError('Invalid common frame')
            index = indices[position]
            audit = dataset.audit[-1]
            old_audit = prior_audits[position]
            for key in ('frame', 'fixed_inputs_sha256', 'clean_links_sha256'):
                if audit[key] != old_audit[key]:
                    raise AssertionError('Existing per-frame input differs: '+str((index, key)))
            input_hash.update(f"{index}:{audit['fixed_inputs_sha256']}".encode())
            links_hash.update(f"{index}:{audit['clean_links_sha256']}".encode())
            snapshot = dataset.clean_snapshot
            batch = train_utils.to_device(raw, torch.device('cuda'))
            fingerprint = tree_hash(batch)
            record = dict(dataset_index=index, input_audit=audit, modes={})
            native_arrays = native_masks = native_features = both_arrays = both_masks = selection_masks = None
            for mode in modes:
                with adapter.mode(mode, batch, snapshot) as variant:
                    result = inference_utils.inference_late_fusion(variant, model, dataset)
                arrays = prediction_arrays(result)
                if mode == 'native_reference':
                    native_arrays = arrays
                    native_masks = dict(adapter.masks)
                    native_features = dict(adapter.feature_inputs)
                    compare_arrays(arrays, load_prediction(source_joint, position), f'previous joint frame{index}')
                    previous_joint_verified += 1
                    gt_hash.update(str((position, arrays['gt_boxes'].shape)).encode())
                    gt_hash.update(arrays['gt_boxes'].tobytes())
                else:
                    if not np.array_equal(arrays['gt_boxes'], native_arrays['gt_boxes']):
                        raise AssertionError('GT changed across diagnostic modes')
                    if any(not torch.equal(value, adapter.feature_inputs[scale]) for scale, value in native_features.items()):
                        raise AssertionError('Before-warp compressed features changed')
                if mode == 'identity':
                    compare_arrays(arrays, native_arrays, f'identity frame{index}')
                    if any(not torch.equal(value, adapter.masks[scale]) for scale, value in native_masks.items()):
                        raise AssertionError('Identity changed original mask')
                    identity_verified += 1
                if mode == 'selection_oracle':
                    selection_masks = dict(adapter.masks)
                if mode == 'alignment_oracle' and any(not torch.equal(value, adapter.masks[scale]) for scale, value in native_masks.items()):
                    raise AssertionError('Alignment intervention changed selection mask')
                if mode == 'both_oracle':
                    both_arrays, both_masks = arrays, dict(adapter.masks)
                    if any(not torch.equal(value, both_masks[scale]) for scale, value in selection_masks.items()):
                        raise AssertionError('Same selection geometry produced different mask')
                if mode == 'clean_pose_reference':
                    compare_arrays(arrays, both_arrays, f'clean-pose oracle frame{index}')
                    compare_arrays(arrays, load_prediction(source_age, position), f'previous age-only frame{index}')
                    if any(not torch.equal(value, adapter.masks[scale]) for scale, value in both_masks.items()):
                        raise AssertionError('Both-oracle masks differ from native clean-pose forward')
                    oracle_verified += 1
                    previous_age_verified += 1
                masks = compare_masks(native_masks, adapter.masks)
                for row in masks.values():
                    total = totals[mode]
                    total['selected'] += row['selected']
                    total['cells'] += row['remote_cells']
                    for key in ('flipped', 'intersection', 'union'):
                        total[key] += row[key]
                metrics = {}
                for iou in stats[mode]:
                    offset = len(stats[mode][iou]['tp'])
                    eval_utils.caluclate_tp_fp(result['pred_box_tensor'], result['pred_score'], result['gt_box_tensor'], stats[mode], iou)
                    metrics[str(iou)] = dict(tp=int(sum(stats[mode][iou]['tp'][offset:])), fp=int(sum(stats[mode][iou]['fp'][offset:])))
                record['modes'][mode] = dict(masks_by_scale=masks, warp_routing=list(adapter.warp_audit), metrics=metrics)
                write_prediction(archives[mode], position, arrays)
            if tree_hash(batch) != fingerprint:
                raise AssertionError('Original collated batch mutated by diagnostic')
            log.write(json.dumps(record, allow_nan=False)+'\n')
            if (position+1) % 100 == 0:
                print(f'Diagnostic completed {position+1}/{len(indices)}', flush=True)
    rows = {}
    frame_hash = hashlib.sha256(json.dumps(indices).encode()).hexdigest()
    for mode in modes:
        ap = eval_utils.eval_final_results(stats[mode], str(out/mode), infer_info=mode)
        count = totals[mode]
        rows[mode] = dict(frames=len(indices), gt_sha256=gt_hash.hexdigest(), frame_indices_sha256=frame_hash,
            ap30=ap[0], ap50=ap[1], ap70=ap[2], selected_remote_positions=count['selected'],
            available_remote_positions=count['cells'], selected_fraction=count['selected']/count['cells'] if count['cells'] else 0.,
            mask_flip_fraction=count['flipped']/count['cells'] if count['cells'] else 0.,
            mask_jaccard_vs_native=count['intersection']/count['union'] if count['union'] else 1.)
    errors = check_references(rows, prior, indices, input_hash.hexdigest(), links_hash.hexdigest(), args.task == 'smoke')
    if any(not torch.equal(value.detach().cpu(), state[key]) for key, value in model.state_dict().items()):
        errors.append('original_weights_or_buffers_changed')
    if source_hashes(upstream) != original_sources or any(sha(path) != value for path, value in {**baseline, **immutable}.items()):
        errors.append('original_source_or_evidence_changed')
    verify()
    report = dict(status='SELECTION_ALIGNMENT_REFERENCE_FAILED' if errors else 'SELECTION_ALIGNMENT_'+args.task.upper()+'_OK',
        results=rows, settings=settings, reference_errors=errors,
        identity_bitwise_verified_frames=identity_verified, oracle_routing_bitwise_verified_frames=oracle_verified,
        previous_joint_prediction_bitwise_verified_frames=previous_joint_verified, previous_age_prediction_bitwise_verified_frames=previous_age_verified,
        fixed_inputs_sha256=input_hash.hexdigest(), clean_links_sha256=links_hash.hexdigest(),
        reference_status='PARTIAL_PER_FRAME_ZIP_MATCHED' if args.task == 'smoke' else 'MATCHED' if not errors else 'FAILED',
        diagnosis=summarize(rows, prior['ego']['ap70'], prior['clean']['ap70']),
        accounting='Selection counts only, not serialized wire bytes or savings. Model compression and all local features unchanged.',
        scope=settings['scope'])
    save(out/'result.json', report)
    for mode, row in rows.items():
        change = report['diagnosis']['groups'][mode]['change_vs_joint_baseline_pp']
        print(f"{mode}: frames={row['frames']} AP70={row['ap70']:.6f} change_pp={change:+.6f} selected={row['selected_fraction']:.2%} mask_flip={row['mask_flip_fraction']:.2%}")
    print('identity/oracle/previous_joint/previous_age bitwise:', identity_verified, oracle_verified, previous_joint_verified, previous_age_verified)
    print(report['status'], out/'result.json', flush=True)
    if errors:
        raise AssertionError(str(errors))


if __name__ == '__main__':
    main()
