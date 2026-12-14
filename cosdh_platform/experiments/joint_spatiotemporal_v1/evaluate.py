"""One original CoSDH evaluation condition, without communication/model changes."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from joint_dataset import JointDataset, common_indices, case_plan, tree_hash, fixed_inputs, topology
from release import HERE, read, save, sha, verify, check_baseline, source_hashes


class PlainDataset:
    def __init__(self, base):
        self.base = base
        self.audit = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        self.audit.append(dict(frame=index, history=None, pose=None,
            fixed_inputs_sha256=tree_hash(fixed_inputs(item)), clean_links_sha256=tree_hash(topology(item))))
        return item


def seed_data(seed):
    # Match the existing age evaluator: reseed AFTER model creation/loading,
    # immediately before test dataset construction. Model initialization RNG
    # must not change point shuffling across cases.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def ego_inference(batch, model, dataset):
    original = batch['ego']
    ego = dict(original)
    lidar = original['processed_lidar']
    keep = lidar['voxel_coords'][:, 0] == 0
    ego['processed_lidar'] = {key: value[keep] if key in ('voxel_features', 'voxel_coords', 'voxel_num_points') else value
                              for key, value in lidar.items()}
    ego['record_len'] = torch.ones_like(original['record_len'])
    ego['pairwise_t_matrix'] = original['pairwise_t_matrix'][:, :1, :1]
    ego['_ego_flag'] = True
    output = model(ego)
    pred, score, gt = dataset.post_process({'ego': original}, {'ego': output})
    expected_gt = dataset.post_processor.generate_gt_bbx({'ego': original}, project_to_ego=False)
    if not torch.equal(gt, expected_gt):
        raise AssertionError('Ego reference changed merged GT')
    return dict(pred_box_tensor=pred, pred_score=score, gt_box_tensor=gt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-root', type=Path, required=True)
    parser.add_argument('--model-dir', dest='model_dir', type=Path, required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--frames', type=int, default=10)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    manifest = verify()
    settings = read(HERE/'settings.json')
    cases = {row['name']: row for row in case_plan(settings)}
    if args.case not in cases or args.frames < 0:
        parser.error('Choose a declared case and a nonnegative frame limit')
    condition = cases[args.case]
    args.upstream_root = args.upstream_root.resolve()
    args.model_dir = args.model_dir.resolve()
    out = args.output_dir.resolve()
    if out.exists():
        raise FileExistsError('Use a new output directory: '+str(out))
    baseline = check_baseline(args.model_dir)
    before = source_hashes(args.upstream_root)
    if not torch.cuda.is_available() or os.environ.get('PYTHONHASHSEED') != '0':
        raise RuntimeError('Server CUDA and PYTHONHASHSEED=0 required; use run.py')
    sys.path.insert(0, str(args.upstream_root))
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opencood.tools import train_utils, inference_utils
    from opencood.data_utils.datasets import build_dataset
    from opencood.utils import eval_utils
    cfg = load_yaml(None, args)
    for key in ('root_dir', 'validate_dir', 'test_dir'):
        if key in cfg and not Path(cfg[key]).is_absolute():
            cfg[key] = str(args.upstream_root/cfg[key])
    cfg['validate_dir'] = cfg['test_dir']
    cfg['fusion']['core_method'] = 'intermediatelate'
    if cfg.get('noise_setting', {}).get('add_noise', False) or 'box_align' in cfg:
        raise ValueError('Original configuration must have no built-in noise or correction')
    model = train_utils.create_model(cfg)
    state = torch.load(args.model_dir/'net_epoch26.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    seed_data(settings['seed'])
    base = build_dataset(cfg, visualize=True, train=False)
    if base.proj_first or base.train:
        raise ValueError('Test data and sender-local voxel inputs required')
    indices = common_indices(base.len_record, settings['common_history_margin'])
    if not args.frames and len(indices) != settings['expected_full_frames']:
        raise ValueError('Unexpected common evaluation frame count: '+str(len(indices)))
    if args.frames:
        indices = indices[:args.frames]
    if not indices:
        raise RuntimeError('No common frames')
    dataset = JointDataset(base, condition['age'], condition['xy'], condition['yaw'], settings['seed']) if condition['inject'] else PlainDataset(base)
    loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=0,
                        collate_fn=dataset.collate_batch_test, shuffle=False)
    out.mkdir(parents=True, exist_ok=False)
    save(out/'provenance.json', dict(condition=condition, settings=settings, release_sha256=manifest,
        original_source_sha256=before, baseline=baseline, model_loading='strict=True', training=False,
        argv=sys.argv, processing_order=['historical_observation_selection', 'remote_pose_estimate_error',
                                       'original_supply_demand_compression_fusion', 'original_late_fusion', 'current_GT_evaluation']))
    save(out/'frame_indices.json', indices)
    stats = {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)}
    import hashlib
    gt_hash, fixed_hash, links_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    completed = 0
    with torch.no_grad(), (out/'frames.jsonl').open('w', encoding='utf-8') as log, \
         ZipFile(out/'predictions.zip', 'x', compression=ZIP_STORED, allowZip64=True) as archive:
        for position, batch in enumerate(loader):
            if batch is None:
                raise RuntimeError('Invalid common frame: '+str(indices[position]))
            index = indices[position]
            audit = dataset.audit[-1]
            if audit['frame'] != index:
                raise AssertionError('Dataset audit mismatch')
            batch = train_utils.to_device(batch, torch.device('cuda'))
            result = inference_utils.inference_late_fusion(batch, model, dataset) if condition['mode'] == 'collaborative' else ego_inference(batch, model, dataset)
            gt = result['gt_box_tensor'].detach().cpu().contiguous().numpy()
            # Preserve the old age evaluator's GT digest definition.
            gt_hash.update(str((position, gt.shape)).encode())
            gt_hash.update(gt.tobytes())
            fixed_hash.update(f"{index}:{audit['fixed_inputs_sha256']}".encode())
            links_hash.update(f"{index}:{audit['clean_links_sha256']}".encode())
            row = dict(**audit, gt_count=len(gt), metrics={})
            for iou in stats:
                offset = len(stats[iou]['tp'])
                eval_utils.caluclate_tp_fp(result['pred_box_tensor'], result['pred_score'], result['gt_box_tensor'], stats, iou)
                row['metrics'][str(iou)] = dict(tp=int(sum(stats[iou]['tp'][offset:])), fp=int(sum(stats[iou]['fp'][offset:])))
            pred, score = result['pred_box_tensor'], result['pred_score']
            stream = BytesIO()
            np.savez_compressed(stream,
                pred_boxes=np.empty((0, 8, 3), dtype=np.float32) if pred is None else pred.detach().cpu().numpy(),
                pred_scores=np.empty((0,), dtype=np.float32) if score is None else score.detach().cpu().numpy(), gt_boxes=gt)
            archive.writestr(f'{position:06d}.npz', stream.getvalue())
            log.write(json.dumps(row, allow_nan=False)+'\n')
            completed += 1
            if completed % 100 == 0:
                print(f'Completed {completed}/{len(indices)}', flush=True)
    ap = eval_utils.eval_final_results(stats, str(out), infer_info=condition['name'])
    if completed != len(indices):
        raise AssertionError('Incomplete frame traversal')
    if any(not torch.equal(value.detach().cpu(), state[key]) for key, value in model.state_dict().items()):
        raise AssertionError('Original perception parameters/buffers changed during evaluation')
    if source_hashes(args.upstream_root) != before or any(sha(path) != expected for path, expected in baseline.items()):
        raise AssertionError('Original sources/checkpoint changed')
    verify()
    summary = dict(status='ORIGINAL_COSDH_JOINT_CASE_OK', condition=condition, epoch=26, seed=settings['seed'],
        completed_frames=completed, gt_sha256=gt_hash.hexdigest(), frame_indices_sha256=hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
        fixed_inputs_sha256=fixed_hash.hexdigest(), clean_links_sha256=links_hash.hexdigest(),
        ap30=ap[0], ap50=ap[1], ap70=ap[2], late_fusion_enabled=condition['mode'] == 'collaborative',
        common_history_margin=settings['common_history_margin'], invariant_audit_frames=len(dataset.audit),
        scope=settings['scope'], time_basis=settings['time_basis'])
    save(out/'result.json', summary)
    print(f"{summary['status']} {condition['name']} frames={completed} AP50={ap[1]:.6f} AP70={ap[2]:.6f}", flush=True)


if __name__ == '__main__':
    main()
