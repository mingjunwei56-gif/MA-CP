"""Warm-start existing conditional codec; train only semantic spatial selection."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as phase1
import numpy as np
import torch
from bridge import FrozenCoSDHPair
from codec import PairCodec
from increment_codec import SemanticIncrementCodec
from evaluation_repro import (prepare_reference_validation, restore_rng, rng_fingerprint,
                             tensor_mapping_hash, persist_reference_check)


def verify():
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if phase1.sha(HERE / name) != expected:
            raise ValueError('Increment release differs: ' + name)
    phase1.verify()
    return manifest


def epoch(wrapper, data, criterion, settings, train=False, optimizer=None, limit=0):
    from opencood.tools.train_utils import to_device
    wrapper.train(train)
    wrapper.codec.selection_mode = 'learned'
    total_loss = total_objective = total_bytes = selected = positions = count = 0
    gradient = None
    for batch in data:
        if batch is None:
            continue
        if limit and count >= limit:
            break
        batch = to_device(batch, settings['device'])
        with torch.set_grad_enabled(train):
            pred = wrapper(batch['ego'])
            detection = criterion(pred, batch['ego']['label_dict'])
            rate = wrapper.codec.last_soft_rate
            objective = detection + settings['rate_weight'] * rate
            if not torch.isfinite(objective):
                raise FloatingPointError('Nonfinite objective')
            if train:
                optimizer.zero_grad(set_to_none=True)
                if count == 0:
                    parameters = list(wrapper.codec.policies.parameters())
                    task_grads = torch.autograd.grad(detection, parameters, retain_graph=True, allow_unused=True)
                    rate_grads = torch.autograd.grad(rate, parameters, retain_graph=True, allow_unused=True)
                    gradient = dict(task_abs_sum=sum(float(g.abs().sum()) for g in task_grads if g is not None),
                                    rate_abs_sum=sum(float(g.abs().sum()) for g in rate_grads if g is not None),
                                    finite=all(bool(torch.isfinite(g).all()) for g in (*task_grads, *rate_grads) if g is not None))
                    if not gradient['finite'] or min(gradient['task_abs_sum'], gradient['rate_abs_sum']) <= 0:
                        raise AssertionError('Selection must receive both task and rate gradients')
                objective.backward()
                optimizer.step()
        total_loss += float(detection.detach())
        total_objective += float(objective.detach())
        total_bytes += wrapper.codec.last_ledger['total_application_bytes']
        selected += sum(row['selected'] for row in wrapper.codec.last_ledger['scales'])
        positions += sum(row['total'] for row in wrapper.codec.last_ledger['scales'])
        count += 1
        if count % 200 == 0:
            print(f'batches={count} det_loss={total_loss/count:.6f} bytes={total_bytes/count:.1f} selected={selected/positions:.2%}', flush=True)
    if not count:
        raise RuntimeError('No eligible samples')
    return dict(batches=count, mean_detection_loss=total_loss/count, mean_objective=total_objective/count,
                mean_application_bytes=total_bytes/count, selected_fraction=selected/positions, first_batch_gradients=gradient)


def evaluate(wrapper, dataset, criterion, config, args, out, dense_state):
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    modes = ('ego', 'dense_conditional', 'semantic_increment')
    stats = {m: {t: dict(tp=[], fp=[], gt=0, score=[]) for t in (.3, .5, .7)} for m in modes}
    totals = {m: dict(bytes=0, feedback=0, feature=0, loss=0., negative=0, selected=0, positions=0) for m in modes}
    dataset, original, validation_rng = prepare_reference_validation(
        phase1, args, config, dense_state, PairCodec, wrapper.perception)
    wrapper.eval()
    used = []
    gt_hash = hashlib.sha256()
    masks = {}
    input_hash = hashlib.sha256()
    head_verified = 0
    (out/'evaluation_initialization.json').write_text(json.dumps(dict(
        version='fresh-reference-validation-v2', rng_sha256=rng_fingerprint(validation_rng),
        seed=config['seed'], fresh_dataset=True, frozen_perception_matches_original=True,
        reason='Validation preprocessing shuffles LiDAR points even with train=False; reproduce standalone reference initialization.'), indent=2), encoding='utf-8')
    restore_rng(validation_rng)
    with torch.no_grad(), (out / 'frame_results.jsonl').open('w', encoding='utf-8') as log:
        for index, batch in enumerate(phase1.loader(dataset, config, False)):
            if batch is None:
                continue
            if args.frames and len(used) >= args.frames:
                break
            batch = to_device(batch, config['device'])
            ego = batch['ego']
            frame_input_hash = tensor_mapping_hash(ego['processed_lidar'])
            input_hash.update(f'{index}:{frame_input_hash}'.encode())
            sender, receiver, pose = wrapper.extract(ego)
            gt = dataset.post_processor.generate_gt_bbx({'ego': ego}, project_to_ego=False)
            gt_hash.update(gt.detach().cpu().numpy().tobytes())
            used.append(index)
            row = dict(dataset_index=index, processed_lidar_sha256=frame_input_hash, variants={})
            ego_loss = None
            for mode in modes:
                if mode == 'ego':
                    pred = wrapper.detect(receiver)
                    ledger = dict(total_application_bytes=0, by_kind={}, scales=[])
                else:
                    wrapper.codec.selection_mode = 'dense' if mode == 'dense_conditional' else 'learned'
                    fused = wrapper.codec(sender, receiver, pose)
                    if mode == 'dense_conditional':
                        expected = original(sender, receiver, pose)
                        if any(not torch.equal(a, b) for a, b in zip(fused, expected)):
                            raise AssertionError('Dense SPI1 path must reproduce existing frozen codec bitwise')
                    pred = wrapper.detect(fused)
                    if mode == 'dense_conditional':
                        expected_pred = wrapper.detect(expected)
                        if any(not torch.equal(pred[k], expected_pred[k]) for k in pred):
                            raise AssertionError('Dense prediction head differs from original conditional path')
                        head_verified += 1
                    ledger = wrapper.codec.last_ledger
                    if mode == 'semantic_increment' and len(used) <= 3:
                        for scale, mask in enumerate(wrapper.codec.last_masks):
                            masks[f'frame_{index}_scale_{scale}'] = mask.cpu().numpy().astype(np.uint8)
                loss = float(criterion(pred, ego['label_dict']))
                if ego_loss is None:
                    ego_loss = loss
                utility = ego_loss - loss
                aggregate = totals[mode]
                aggregate['loss'] += loss
                aggregate['negative'] += int(utility < 0)
                aggregate['bytes'] += ledger['total_application_bytes']
                aggregate['feedback'] += ledger['by_kind'].get('summary', 0)
                aggregate['feature'] += ledger['by_kind'].get('feature', 0)
                aggregate['selected'] += sum(x['selected'] for x in ledger['scales'])
                aggregate['positions'] += sum(x['total'] for x in ledger['scales'])
                boxes, scores = dataset.post_processor.post_process({'ego': ego}, {'ego': pred},
                    confidence_beta=dataset.confidence_beta, confidence_threshold=dataset.confidence_threshold)
                for threshold in stats[mode]:
                    eval_utils.caluclate_tp_fp(boxes, scores, gt, stats[mode], threshold)
                row['variants'][mode] = dict(detection_loss=loss, incremental_task_utility=utility, ledger=ledger)
            log.write(json.dumps(row) + '\n')
            if len(used) % 200 == 0:
                print('Validation frames:', len(used), flush=True)
    if not used:
        raise RuntimeError('No validation frames')
    comparison = {}
    for mode in modes:
        folder = out / mode
        folder.mkdir()
        ap = eval_utils.eval_final_results(stats[mode], str(folder), infer_info=mode)
        total = totals[mode]
        comparison[mode] = dict(frames=len(used), gt_sha256=gt_hash.hexdigest(), ap30=ap[0], ap50=ap[1], ap70=ap[2],
            mean_application_bytes=total['bytes']/len(used), mean_feedback_bytes=total['feedback']/len(used),
            mean_serialized_feature_bytes=total['feature']/len(used), mean_detection_loss=total['loss']/len(used),
            negative_task_utility_fraction=total['negative']/len(used),
            selected_fraction=total['selected']/total['positions'] if total['positions'] else 0.)
    reference = json.loads(args.reference_json.read_text(encoding='utf-8'))['conditional'] if args.reference_json else None
    np.savez_compressed(out / 'first_three_masks.npz', **masks)
    checks = persist_reference_check(out, comparison, reference, frames_limited=bool(args.frames))
    result = dict(results=comparison, sample_indices=used, dense_bitwise_verified_frames=len(used),
        dense_prediction_bitwise_verified_frames=head_verified, processed_lidar_sha256=input_hash.hexdigest(),
        reference_check=checks,
        net_application_saving_fraction=1-comparison['semantic_increment']['mean_application_bytes']/comparison['dense_conditional']['mean_application_bytes'],
        ap70_change_vs_dense_pp=100*(comparison['semantic_increment']['ap70']-comparison['dense_conditional']['ap70']),
        scope='Spatial task-increment prototype, not temporal lossless delta. Only selector is newly trained; summary/codec/perception frozen. Actual variable bytes include feedback/bitmap/headers/pose, no padding or radio claim. No proof that every selected cell is uniquely observed.')
    result['status'] = 'EVALUATION_REFERENCE_FAILED' if checks['status'] == 'FAILED' else 'EVALUATION_COMPLETE_PENDING_FINAL_GUARDS'
    (out/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if checks['status'] == 'FAILED':
        raise AssertionError(f'Dense reference differs; exact differences and all results preserved: {out / "reference_check.json"}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['plan', 'smoke', 'run', 'evaluate'], default='plan')
    parser.add_argument('--selector', type=Path)
    parser.add_argument('--upstream-root', type=Path, default=HERE.parents[3]/'CoSDH-main')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--warm-start', type=Path, default=HERE.parent/'runs/train_one_epoch_20261201_000105/conditional/best.pth')
    parser.add_argument('--reference-json', type=Path, default=HERE.parent/'runs/evaluate_one_epoch_20261201_074550/comparison.json')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--frames', type=int, default=0)
    args = parser.parse_args()
    manifest = verify()
    settings = json.loads((HERE/'settings.json').read_text(encoding='utf-8'))
    if args.task == 'plan':
        print(json.dumps(dict(settings=settings, trainable='spatial selector only', warm_start=str(args.warm_start),
                             pipeline='F_A + delivered Q_B -> learned spatial mask + existing conditional latent -> real sparse vectors/bitmap -> F_B-assisted decode -> task loss'), indent=2))
        return
    if args.frames < 0:
        parser.error('--frames must be nonnegative')
    if args.task == 'evaluate' and not args.selector:
        parser.error('evaluate requires --selector path/to/selector.pth')
    if args.task != 'evaluate' and args.selector:
        parser.error('--selector is for evaluation-only; training starts from the old conditional codec')
    args.upstream_root = args.upstream_root.resolve()
    args.model_dir = (args.model_dir or args.upstream_root/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18').resolve()
    args.warm_start = args.warm_start.resolve()
    args.reference_json = args.reference_json.resolve()
    reference_hash = phase1.sha(args.reference_json)
    warm_hash = phase1.sha(args.warm_start)
    state = torch.load(args.warm_start, map_location='cpu', weights_only=True)
    config = state['config']
    if config['device'] != settings['device'] or config['seed'] != settings['seed'] or config['workers'] != 0:
        raise ValueError('Warm-start environment/seed differs')
    if settings['epochs'] != 1 or not torch.cuda.is_available():
        raise RuntimeError('Server CUDA and one-epoch selector protocol required; use CPU unit tests locally')
    backbone_hash = phase1.sha(args.model_dir/f"net_epoch{config['checkpoint_epoch']}.pth")
    if backbone_hash != '2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2':
        raise ValueError('Original frozen weight differs')
    before = phase1.source_hashes(args.upstream_root)
    phase1.seed(settings['seed'])
    if args.task == 'evaluate':
        _, base, valset, criterion = phase1.build(args, config, train=False, split='validate')
        trainset = None
    else:
        _, base, trainset, criterion = phase1.build(args, config, train=True)
        _, _, valset, _ = phase1.build(args, config, train=False, split='validate')
    codec = SemanticIncrementCodec(config, settings)
    codec.load_dense_checkpoint(state)
    if args.selector:
        selected_state = torch.load(args.selector, map_location='cpu', weights_only=True)
        if selected_state['settings'] != settings or selected_state['codec_config'] != config or selected_state['warm_start_sha256'] != warm_hash:
            raise ValueError('Selector checkpoint provenance differs')
        codec.load_state_dict(selected_state['codec'], strict=True)
        if any(not torch.equal(codec.state_dict()[key], value) for key, value in state['codec'].items()):
            raise ValueError('Selector checkpoint changed the frozen codec')
    wrapper = FrozenCoSDHPair(base, codec).to(settings['device'])
    frozen_before = {k: v.detach().cpu().clone() for k, v in codec.state_dict().items() if not k.startswith('policies.')}
    optimizer = torch.optim.Adam(codec.policies.parameters(), lr=settings['learning_rate'], weight_decay=0.)
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE/'runs'/f'{args.task}_{timestamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    provenance = dict(settings=settings, codec_config=config, warm_start=str(args.warm_start), warm_start_sha256=warm_hash,
        task=args.task, selector=str(args.selector.resolve()) if args.selector else None,
        selector_sha256=phase1.sha(args.selector) if args.selector else None,
        backbone_sha256=backbone_hash, baseline_config_sha256=phase1.sha(args.model_dir/'config.yaml'),
        reference_sha256=reference_hash, upstream_source_sha256=before, release_source_sha256=manifest,
        trainable=sum(p.numel() for p in codec.policies.parameters()),
        scope='Only policy is trained for one epoch. No claim of convergence or equal extra training versus old independent baseline.')
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    if args.task != 'evaluate':
        phase1.seed(settings['seed'])
        train = epoch(wrapper, phase1.loader(trainset, config, True), criterion, settings, True, optimizer,
                      limit=1 if args.task == 'smoke' else 0)
        validate = epoch(wrapper, phase1.loader(valset, config, False), criterion, settings,
                         limit=1 if args.task == 'smoke' else 0)
        (out/'training.json').write_text(json.dumps(dict(train=train, validate=validate), indent=2), encoding='utf-8')
    for key, value in frozen_before.items():
        if not torch.equal(codec.state_dict()[key].detach().cpu(), value):
            raise AssertionError('Frozen conditional codec changed: '+key)
    if any(p.grad is not None for p in base.parameters()):
        raise AssertionError('Perception weights received parameter gradients')
    if args.task != 'evaluate':
        torch.save(dict(codec=codec.state_dict(), codec_config=config, settings=settings, warm_start_sha256=warm_hash), out/'selector.pth')
    if args.task == 'smoke':
        args.frames = 10
    result = evaluate(wrapper, valset, criterion, config, args, out, state)
    if phase1.source_hashes(args.upstream_root) != before or phase1.sha(args.warm_start) != warm_hash:
        raise AssertionError('Original source or warm-start checkpoint changed')
    result['status'] = {'smoke': 'SEMANTIC_INCREMENT_SMOKE_ONLY',
                        'run': 'SEMANTIC_INCREMENT_TRAIN_VALIDATE_COMPLETED',
                        'evaluate': 'SEMANTIC_INCREMENT_EVALUATE_COMPLETED'}[args.task]
    (out/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    for name, row in result['results'].items():
        print(f"{name}: frames={row['frames']} AP50={row['ap50']:.6f} AP70={row['ap70']:.6f} bytes={row['mean_application_bytes']:.1f} selected={row['selected_fraction']:.2%}", flush=True)
    print('net_application_saving:', result['net_application_saving_fraction'], 'AP70_change_pp:', result['ap70_change_vs_dense_pp'], flush=True)
    print(result['status'], out, flush=True)


if __name__ == '__main__':
    main()
