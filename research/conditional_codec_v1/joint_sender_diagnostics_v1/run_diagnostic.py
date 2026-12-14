"""Read-only full-open diagnosis of completed joint sender models on validation."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys
from diagnostic_logic import CASES, SPARSE_THRESHOLD, NEW_STAGE_MARGIN_PP, check_reference, diagnose

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOINT = ROOT/'joint_sender_v1'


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
            raise ValueError('Release/dependency differs: '+name)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('plan', 'evaluate'), default='plan')
    parser.add_argument('--run-dir', type=Path, default=JOINT/'runs/run_20261205_002134')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    manifest = verify()
    if args.task == 'plan':
        print('Validation only; no training; fixed cases:', CASES)
        print('Reproduce dense reference and both sparse0.50 results; force all positions on for each trained codec.')
        print('New stage AP70 drop margin:', NEW_STAGE_MARGIN_PP, 'pp; previous 1-pp conclusions retained.')
        return
    run = args.run_dir.resolve()
    old = read(run/'result.json')
    provenance = read(run/'provenance.json')
    if old['status'] != 'JOINT_SENDER_VALIDATION_COMPLETED':
        raise ValueError('Completed full joint validation required')
    if read(run/'training_comparison.json')['status'] != 'MATCHED_INITIALIZATION_AND_TRAINING_INPUTS':
        raise ValueError('Training comparability was not verified')
    sys.path.insert(0, str(JOINT))
    import run_joint
    if run_joint.verify() != provenance['release_sha256']:
        raise ValueError('Joint release differs from trained run')
    sys.path.insert(0, str(ROOT/'semantic_increment_v1'))
    import run_increment as engine
    engine.verify()
    from joint_codec import JointCodec
    from evaluation_repro import prepare_reference_validation, restore_rng, rng_fingerprint, tensor_mapping_hash
    import torch
    phase1 = engine.phase1
    settings = read(JOINT/'settings.json')
    if settings != provenance['settings']:
        raise ValueError('Training settings changed')
    warm = ROOT/'runs/train_one_epoch_20261201_000105/conditional/best.pth'
    for path, expected in provenance['immutable_inputs_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Original input changed: '+path)
    if str(warm) not in provenance['immutable_inputs_sha256']:
        raise ValueError('Unexpected warm-start path')
    checkpoint_hashes = read(run/'evaluation_checkpoints.json')
    paths = {architecture: run/architecture/'joint.pth' for architecture in ('separate', 'shared')}
    for path in paths.values():
        if sha(path) != checkpoint_hashes[str(path)]:
            raise ValueError('Joint checkpoint changed')
    immutable = {str(path): sha(path) for path in [warm, run/'result.json', run/'provenance.json', *paths.values()]}
    config = provenance['codec_config']
    if config['workers'] != 0 or not torch.cuda.is_available():
        raise RuntimeError('Server CUDA, workers=0 required')
    dense_state = torch.load(warm, map_location='cpu', weights_only=True)
    if dense_state['config'] != config:
        raise ValueError('Dense config differs')
    args.upstream_root = (HERE.parents[3]/'CoSDH-main').resolve()
    args.model_dir = args.upstream_root/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18'
    if sha(args.model_dir/f"net_epoch{config['checkpoint_epoch']}.pth") != provenance['backbone_sha256']:
        raise ValueError('Perception checkpoint changed')
    sources = phase1.source_hashes(args.upstream_root)
    if sources != provenance['original_source_sha256']:
        raise ValueError('Perception sources changed')
    phase1.seed(settings['seed'])
    _, base, _, _ = phase1.build(args, config, train=False, split='validate')
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    codecs, before = {}, {}
    for architecture, path in paths.items():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['architecture'] != architecture or state['settings'] != settings or state['codec_config'] != config or state['warm_start_sha256'] != sha(warm):
            raise ValueError('Joint checkpoint metadata differs')
        codec = JointCodec(config, settings, architecture).to(config['device']).eval()
        codec.load_state_dict(state['codec'], strict=True)
        for parameter in codec.parameters():
            parameter.requires_grad_(False)
        codecs[architecture] = codec
        before[architecture] = {key: val.detach().cpu().clone() for key, val in codec.state_dict().items()}
    wrapper = engine.FrozenCoSDHPair(base, codecs['shared']).to(config['device']).eval()
    dataset, original, rng = prepare_reference_validation(phase1, args, config, dense_state, engine.PairCodec, wrapper.perception)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE/'runs'/('all_open_'+stamp)).resolve()
    out.mkdir(parents=True, exist_ok=False)
    save(out/'provenance.json', dict(source_run=str(run), split='validate', cases=CASES,
        sparse_threshold=SPARSE_THRESHOLD, new_stage_ap70_margin_pp=NEW_STAGE_MARGIN_PP,
        prior_1pp_decisions_preserved=True, immutable_inputs_sha256=immutable, release_sha256=manifest,
        rng_sha256=rng_fingerprint(rng), training=False,
        scope='Full-open mask counterfactual; unchanged trained weights. No new temporal/pose/channel factors.'))
    stats = {name: {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)} for name, _, _ in CASES}
    totals = {name: dict(bytes=0, feedback=0, selected=0, positions=0) for name in stats}
    used = []
    gt_hash, input_hash = hashlib.sha256(), hashlib.sha256()
    restore_rng(rng)
    with torch.no_grad(), (out/'frames.jsonl').open('w', encoding='utf-8') as log:
        for index, batch in enumerate(phase1.loader(dataset, config, False)):
            if batch is None:
                continue
            ego = to_device(batch, config['device'])['ego']
            signature = tensor_mapping_hash(ego['processed_lidar'])
            input_hash.update(f'{index}:{signature}'.encode())
            sender, receiver, pose = wrapper.extract(ego)
            gt = dataset.post_processor.generate_gt_bbx({'ego': ego}, project_to_ego=False)
            gt_hash.update(gt.detach().cpu().numpy().tobytes())
            used.append(index)
            record = dict(dataset_index=index, processed_lidar_sha256=signature, cases={})
            for name, architecture, mode in CASES:
                if architecture is None:
                    fused = original(sender, receiver, pose)
                    raw = original.last_ledger
                    ledger = dict(total_application_bytes=raw['message_bytes'], by_kind=raw['by_kind'])
                    selected = positions = sum(x.shape[-2]*x.shape[-1] for x in sender)
                else:
                    codec = codecs[architecture]
                    codec.selection_mode = mode
                    codec.settings['threshold'] = SPARSE_THRESHOLD
                    fused = codec(sender, receiver, pose)
                    ledger = codec.last_ledger
                    selected = sum(x['selected'] for x in ledger['scales'])
                    positions = sum(x['total'] for x in ledger['scales'])
                    if mode == 'dense' and selected != positions:
                        raise AssertionError('Full-open mode lost positions')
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
                print('Diagnostic frames:', len(used), flush=True)
    if not used:
        raise RuntimeError('No eligible frames')
    rows = {}
    for name, architecture, mode in CASES:
        folder = out/name
        folder.mkdir()
        ap = eval_utils.eval_final_results(stats[name], str(folder), infer_info=name)
        total = totals[name]
        rows[name] = dict(frames=len(used), gt_sha256=gt_hash.hexdigest(), architecture=architecture,
            mode=mode, ap30=ap[0], ap50=ap[1], ap70=ap[2], mean_application_bytes=total['bytes']/len(used),
            mean_feedback_bytes=total['feedback']/len(used), selected_fraction=total['selected']/total['positions'])
    errors = check_reference(old, rows, used, input_hash.hexdigest())
    for architecture, values in before.items():
        if any(not torch.equal(value, codecs[architecture].state_dict()[key].detach().cpu()) for key, value in values.items()):
            errors.append('weights_changed:'+architecture)
    if phase1.source_hashes(args.upstream_root) != sources or any(sha(path) != value for path, value in immutable.items()):
        errors.append('source_or_input_changed')
    report = dict(status='DIAGNOSTIC_REFERENCE_FAILED' if errors else 'JOINT_ALL_OPEN_DIAGNOSTIC_COMPLETED',
        results=rows, reference_errors=errors, sample_indices=used, processed_lidar_sha256=input_hash.hexdigest())
    if not errors:
        report['diagnosis'] = diagnose(rows)
    save(out/'result.json', report)
    if errors:
        raise AssertionError(str(errors))
    for name, row in rows.items():
        print(f"{name}: AP70={row['ap70']:.6f} bytes={row['mean_application_bytes']:.1f} selected={row['selected_fraction']:.2%}")
    for architecture, item in report['diagnosis']['architectures'].items():
        print(architecture, 'old_dense_minus_joint_dense_pp:', item['old_dense_minus_joint_dense_pp'],
              'joint_dense_minus_sparse_pp:', item['joint_dense_minus_sparse_pp'])
    print('references: MATCHED; frames:', len(used))
    print(report['status'], out/'result.json', flush=True)


if __name__ == '__main__':
    main()
