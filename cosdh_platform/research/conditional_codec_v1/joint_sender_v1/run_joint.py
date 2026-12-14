"""One-epoch separate/shared joint training; validation only; immutable old sources."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def verify():
    manifest = read(HERE/'manifest.json')
    for name, expected in manifest.items():
        if sha(HERE/name) != expected:
            raise ValueError('Source/dependency differs: '+name)
    return manifest


def train_epoch(wrapper, dataset, criterion, config, settings, phase1, audit_gradient, mapping_hash, limit):
    import torch
    from opencood.tools.train_utils import to_device
    wrapper.train()
    optimizer = torch.optim.Adam(wrapper.codec.parameters(), lr=settings['learning_rate'], weight_decay=0.)
    total_loss = total_rate = total_bytes = count = 0
    inputs = hashlib.sha256()
    gradient = None
    frozen = {key: val.detach().cpu().clone() for key, val in wrapper.perception.state_dict().items()}
    phase1.seed(settings['seed'])
    for batch in phase1.loader(dataset, config, True):
        if batch is None:
            continue
        if limit and count >= limit:
            break
        inputs.update(mapping_hash(batch['ego']['processed_lidar']).encode())
        inputs.update(mapping_hash(batch['ego']['label_dict']).encode())
        batch = to_device(batch, config['device'])
        prediction = wrapper(batch['ego'])
        task_loss = criterion(prediction, batch['ego']['label_dict'])
        rate = wrapper.codec.last_soft_rate
        loss = task_loss+settings['rate_weight']*rate
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite joint loss')
        optimizer.zero_grad(set_to_none=True)
        if count == 0:
            gradient = audit_gradient(task_loss, rate, wrapper.codec)
        loss.backward()
        optimizer.step()
        count += 1
        total_loss += float(task_loss.detach())
        total_rate += float(rate.detach())
        total_bytes += wrapper.codec.last_ledger['total_application_bytes']
        if count % 200 == 0:
            print(f"{wrapper.codec.architecture} batches={count} loss={total_loss/count:.6f} bytes={total_bytes/count:.1f}", flush=True)
    if not count:
        raise RuntimeError('No training samples')
    if any(p.grad is not None for p in wrapper.perception.parameters()) or any(not torch.equal(value, wrapper.perception.state_dict()[key].detach().cpu()) for key, value in frozen.items()):
        raise AssertionError('Frozen CoSDH weights/buffers changed')
    return dict(batches=count, training_input_and_label_sha256=inputs.hexdigest(),
                mean_detection_loss=total_loss/count, mean_soft_rate=total_rate/count,
                mean_application_bytes=total_bytes/count, first_batch_gradients=gradient)


def evaluate(args, config, settings, dense_state, paths, out, engine, codec_class):
    import torch
    from evaluation_repro import prepare_reference_validation, restore_rng, rng_fingerprint, tensor_mapping_hash
    phase1 = engine.phase1
    phase1.seed(settings['seed'])
    _, base, _, _ = phase1.build(args, config, train=False, split='validate')
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    codecs = {}
    states_before = {}
    for architecture in settings['architectures']:
        state = torch.load(paths[architecture], map_location='cpu', weights_only=True)
        if state['architecture'] != architecture or state['settings'] != settings or state['codec_config'] != config or state['warm_start_sha256'] != sha(args.warm_start):
            raise ValueError('Joint checkpoint provenance differs')
        codec = codec_class(config, settings, architecture).to(config['device']).eval()
        codec.load_state_dict(state['codec'], strict=True)
        for parameter in codec.parameters():
            parameter.requires_grad_(False)
        codecs[architecture] = codec
        states_before[architecture] = {key: val.detach().cpu().clone() for key, val in codec.state_dict().items()}
    wrapper = engine.FrozenCoSDHPair(base, codecs['shared']).to(config['device']).eval()
    dataset, original, rng = prepare_reference_validation(phase1, args, config, dense_state, engine.PairCodec, wrapper.perception)
    cases = [('dense_reference', None, None)]+[(f'{architecture}_{threshold:.2f}', architecture, threshold)
             for architecture in settings['architectures'] for threshold in settings['validation_thresholds']]
    stats = {name: {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)} for name, _, _ in cases}
    totals = {name: dict(bytes=0, feedback=0, selected=0, positions=0) for name in stats}
    used = []
    gt_hash, input_hash = hashlib.sha256(), hashlib.sha256()
    save(out/'validation_initialization.json', dict(split='validate', rng_sha256=rng_fingerprint(rng), thresholds=settings['validation_thresholds']))
    restore_rng(rng)
    with torch.no_grad(), (out/'validation_frames.jsonl').open('w', encoding='utf-8') as log:
        for index, batch in enumerate(phase1.loader(dataset, config, False)):
            if batch is None:
                continue
            if args.frames and len(used) >= args.frames:
                break
            ego = to_device(batch, config['device'])['ego']
            signature = tensor_mapping_hash(ego['processed_lidar'])
            input_hash.update(f'{index}:{signature}'.encode())
            sender, receiver, pose = wrapper.extract(ego)
            gt = dataset.post_processor.generate_gt_bbx({'ego': ego}, project_to_ego=False)
            gt_hash.update(gt.detach().cpu().numpy().tobytes())
            used.append(index)
            record = dict(dataset_index=index, processed_lidar_sha256=signature, cases={})
            for name, architecture, threshold in cases:
                if architecture is None:
                    fused = original(sender, receiver, pose)
                    raw = original.last_ledger
                    ledger = dict(total_application_bytes=raw['message_bytes'], by_kind=raw['by_kind'],
                                  scope='Original dense conditional codec actual bytes; artificial fixed-budget padding excluded.')
                    selected = positions = sum(x.shape[-2]*x.shape[-1] for x in sender)
                else:
                    codec = codecs[architecture]
                    codec.settings['threshold'] = threshold
                    fused = codec(sender, receiver, pose)
                    ledger = codec.last_ledger
                    selected = sum(x['selected'] for x in ledger['scales'])
                    positions = sum(x['total'] for x in ledger['scales'])
                predictions = wrapper.detect(fused)
                total = totals[name]
                total['bytes'] += ledger['total_application_bytes']
                total['feedback'] += ledger['by_kind']['summary']
                total['selected'] += selected
                total['positions'] += positions
                boxes, scores = dataset.post_processor.post_process({'ego': ego}, {'ego': predictions},
                    confidence_beta=dataset.confidence_beta, confidence_threshold=dataset.confidence_threshold)
                for iou in stats[name]:
                    eval_utils.caluclate_tp_fp(boxes, scores, gt, stats[name], iou)
                record['cases'][name] = ledger
            log.write(json.dumps(record)+'\n')
            if len(used) % 200 == 0:
                print('Validation frames:', len(used), flush=True)
    if not used:
        raise RuntimeError('No validation frames')
    rows = {}
    for name, architecture, threshold in cases:
        destination = out/name
        destination.mkdir()
        ap = eval_utils.eval_final_results(stats[name], str(destination), infer_info=name)
        total = totals[name]
        rows[name] = dict(architecture=architecture, threshold=threshold, frames=len(used), gt_sha256=gt_hash.hexdigest(),
            ap30=ap[0], ap50=ap[1], ap70=ap[2], mean_application_bytes=total['bytes']/len(used),
            mean_feedback_bytes=total['feedback']/len(used), selected_fraction=total['selected']/total['positions'])
    errors = []
    reference = read(args.reference_json)['conditional']
    if not args.frames:
        for key in ('frames', 'gt_sha256'):
            if rows['dense_reference'][key] != reference[key]:
                errors.append('dense_reference:'+key)
        for key in ('ap30', 'ap50', 'ap70'):
            if abs(rows['dense_reference'][key]-reference[key]) > 1e-7:
                errors.append('dense_reference:'+key)
    for architecture, weights in states_before.items():
        if any(not torch.equal(value, codecs[architecture].state_dict()[key].detach().cpu()) for key, value in weights.items()):
            errors.append('evaluation_weights_changed:'+architecture)
    dense = rows['dense_reference']
    for row in rows.values():
        row['saving_vs_original_dense_fraction'] = 1-row['mean_application_bytes']/dense['mean_application_bytes']
        row['ap70_drop_vs_original_dense_pp'] = 100*(dense['ap70']-row['ap70'])
    result = dict(status='VALIDATION_REFERENCE_FAILED' if errors else 'JOINT_SENDER_SMOKE_ONLY' if args.frames else 'JOINT_SENDER_VALIDATION_COMPLETED',
        reference_errors=errors, results=rows, sample_indices=used, processed_lidar_sha256=input_hash.hexdigest(),
        scope='Validation only. Shared versus independent copies of function-matched sender trunks; all new communication modules jointly trained. Parameter counts differ and are reported. No original-CoSDH equivalence, radio cost or held-out test claim.')
    save(out/'result.json', result)
    if errors:
        raise AssertionError(str(errors))
    for name, row in rows.items():
        print(f"{name}: AP70={row['ap70']:.6f} bytes={row['mean_application_bytes']:.1f} selected={row['selected_fraction']:.2%} drop_pp={row['ap70_drop_vs_original_dense_pp']:.6f}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('plan', 'smoke', 'run', 'evaluate'), default='plan')
    parser.add_argument('--trained-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--frames', type=int, default=0)
    parser.add_argument('--warm-start', type=Path, default=ROOT/'runs/train_one_epoch_20261201_000105/conditional/best.pth')
    parser.add_argument('--reference-json', type=Path, default=ROOT/'runs/evaluate_one_epoch_20261201_074550/comparison.json')
    args = parser.parse_args()
    manifest = verify()
    settings = read(HERE/'settings.json')
    if args.task == 'plan':
        print(json.dumps(settings, indent=2))
        print('New communication modules jointly trained; original CoSDH frozen. Separate duplicates sender trunk; shared ties it. Same initial functions, different parameter counts. Validation only.')
        return
    if args.frames < 0 or settings['epochs'] != 1 or settings['seed'] != 303:
        parser.error('One epoch, seed303, nonnegative frame limit required')
    if (args.task == 'evaluate') != bool(args.trained_dir):
        parser.error('--trained-dir is required only for evaluation recovery')
    sys.path.insert(0, str(ROOT/'semantic_increment_v1'))
    import run_increment as engine
    engine.verify()
    from joint_codec import JointCodec, task_gradient_audit
    from evaluation_repro import tensor_mapping_hash
    import torch
    phase1 = engine.phase1
    if not torch.cuda.is_available():
        raise RuntimeError('Use server CUDA for real training; local CPU tests are separate')
    args.upstream_root = (HERE.parents[3]/'CoSDH-main').resolve()
    args.model_dir = args.upstream_root/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    args.warm_start = args.warm_start.resolve()
    args.reference_json = args.reference_json.resolve()
    dense_state = torch.load(args.warm_start, map_location='cpu', weights_only=True)
    config = dense_state['config']
    if config['seed'] != settings['seed'] or config['device'] != settings['device'] or config['workers'] != 0:
        raise ValueError('Warm-start environment differs')
    backbone = args.model_dir/f"net_epoch{config['checkpoint_epoch']}.pth"
    if sha(backbone) != '2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2':
        raise ValueError('Original perception weights changed')
    sources = phase1.source_hashes(args.upstream_root)
    immutable = {str(path): sha(path) for path in (args.warm_start, args.reference_json, args.model_dir/'config.yaml')}
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE/'runs'/f'{args.task}_{stamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/'provenance.json', dict(settings=settings, codec_config=config, release_sha256=manifest,
        original_source_sha256=sources, immutable_inputs_sha256=immutable, backbone_sha256=sha(backbone),
        task=args.task, training_scope='All new summary/sender/decoder parameters; original perception frozen',
        comparison='Function-matched independent vs tied trunks, same widths/head functions; tied model has fewer trainable parameters.'))
    paths, reports = {}, {}
    if args.task == 'evaluate':
        prior = read(args.trained_dir/'provenance.json')
        if prior['settings'] != settings or prior['release_sha256'] != manifest:
            raise ValueError('Recovery release/settings differ')
        if read(args.trained_dir/'training_comparison.json')['status'] != 'MATCHED_INITIALIZATION_AND_TRAINING_INPUTS':
            raise ValueError('Training comparability not verified')
        if prior['task'] == 'smoke' and not args.frames:
            raise ValueError('Smoke checkpoints require an explicit partial frame limit; cannot be labeled full training')
        paths = {architecture: args.trained_dir/architecture/'joint.pth' for architecture in settings['architectures']}
    else:
        for architecture in settings['architectures']:
            print('Training:', architecture, flush=True)
            phase1.seed(settings['seed'])
            _, base, trainset, criterion = phase1.build(args, config, train=True)
            codec = JointCodec(config, settings, architecture)
            codec.load_warm_start(dense_state)
            common = {key: value for key, value in codec.state_dict().items() if '.selection_trunk.' not in key}
            initial_hash = tensor_mapping_hash(common)
            if reports and initial_hash != reports['separate']['common_initialization_sha256']:
                raise AssertionError('Common initial weights differ')
            wrapper = engine.FrozenCoSDHPair(base, codec).to(config['device'])
            report = train_epoch(wrapper, trainset, criterion, config, settings, phase1, task_gradient_audit,
                                 tensor_mapping_hash, limit=2 if args.task == 'smoke' else 0)
            report['common_initialization_sha256'] = initial_hash
            report['trainable_parameters'] = sum(p.numel() for p in codec.parameters())
            report['parameter_groups'] = {key: sum(p.numel() for p in params) for key, params in codec.gradient_groups().items()}
            destination = out/architecture
            destination.mkdir()
            save(destination/'training.json', report)
            paths[architecture] = destination/'joint.pth'
            torch.save(dict(codec={key: value.detach().cpu() for key, value in codec.state_dict().items()},
                architecture=architecture, settings=settings, codec_config=config,
                warm_start_sha256=sha(args.warm_start)), paths[architecture])
            reports[architecture] = report
            if architecture == 'shared' and any(report[key] != reports['separate'][key] for key in ('batches', 'training_input_and_label_sha256')):
                raise AssertionError('Training input order/preprocessing differs; checkpoints retained, comparison invalid')
            print('TRAINED', architecture, 'batches:', report['batches'], 'parameters:', report['trainable_parameters'], flush=True)
            del wrapper, codec, base, trainset, criterion
        save(out/'training_comparison.json', dict(status='MATCHED_INITIALIZATION_AND_TRAINING_INPUTS', architectures=reports))
    if args.task == 'smoke':
        args.frames = 10
    checkpoint_hashes = {str(path): sha(path) for path in paths.values()}
    save(out/'evaluation_checkpoints.json', checkpoint_hashes)
    result = evaluate(args, config, settings, dense_state, paths, out, engine, JointCodec)
    if phase1.source_hashes(args.upstream_root) != sources or any(sha(path) != value for path, value in {**immutable, **checkpoint_hashes}.items()):
        result['status'] = 'IMMUTABILITY_CHECK_FAILED'
        save(out/'result.json', result)
        raise AssertionError('Source/input changed')
    print(result['status'], out/'result.json', flush=True)


if __name__ == '__main__':
    main()
