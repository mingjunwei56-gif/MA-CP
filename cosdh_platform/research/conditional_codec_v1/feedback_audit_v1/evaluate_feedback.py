"""Paired summary-content audit of one frozen Phase1 conditional checkpoint."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as phase1
import torch
from audit_codec import AuditedConditionalCodec, VARIANTS, code_difference
from bridge import FrozenCoSDHPair
from codec import PairCodec


def verify_files():
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if phase1.sha(HERE / name) != expected:
            raise ValueError('Feedback audit release differs: ' + name)
    phase1.verify()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trained-dir', type=Path, required=True)
    parser.add_argument('--reference-json', type=Path)
    parser.add_argument('--upstream-root', type=Path, default=HERE.parents[3] / 'CoSDH-main')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--frames', type=int, default=0)
    args = parser.parse_args()
    if args.frames < 0:
        parser.error('--frames must be nonnegative; 0 means full validation split')
    release = verify_files()
    args.upstream_root = args.upstream_root.resolve()
    args.model_dir = (args.model_dir or args.upstream_root / 'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18').resolve()
    checkpoint = args.trained_dir.resolve() / 'conditional' / 'best.pth'
    checkpoint_hash = phase1.sha(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = state['config']
    if state['mode'] != 'conditional' or config['workers'] != 0:
        raise ValueError('Expected audited conditional checkpoint and workers=0')
    if config['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use local unit tests, not a claimed AP run')
    backbone_hash = phase1.sha(args.model_dir / f"net_epoch{config['checkpoint_epoch']}.pth")
    if backbone_hash != '2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2':
        raise ValueError('Frozen CoSDH checkpoint differs')
    source_before = phase1.source_hashes(args.upstream_root)
    phase1.seed(config['seed'])
    _, base, dataset, _ = phase1.build(args, config, train=False, split='validate')
    from opencood.tools.train_utils import to_device
    from opencood.utils import eval_utils
    codec = AuditedConditionalCodec(config)
    codec.load_state_dict(state['codec'], strict=True)
    wrapper = FrozenCoSDHPair(base, codec).to(config['device']).eval()
    for parameter in codec.parameters():
        parameter.requires_grad = False
    codec_before = {k: v.detach().cpu().clone() for k, v in codec.state_dict().items()}
    original = PairCodec(config, 'conditional').to(config['device']).eval()
    original.load_state_dict(state['codec'], strict=True)
    out = (args.output_dir or HERE / 'runs' / f'validate_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    provenance = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                      config=config, codec_checkpoint_sha256=checkpoint_hash,
                      backbone_checkpoint_sha256=backbone_hash,
                      baseline_config_sha256=phase1.sha(args.model_dir / 'config.yaml'),
                      upstream_source_sha256=source_before, audit_source_sha256=release,
                      phase1_release_sha256=phase1.sha(HERE.parent / 'release_manifest.json'),
                      reference_sha256=phase1.sha(args.reference_json) if args.reference_json else None,
                      scope='Evaluation-only summary intervention; fixed conditional weights, local decoder context and full paid feedback budget. No training, history or radio.')
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    stats = {mode: {iou: dict(tp=[], fp=[], gt=0, score=[]) for iou in (.3, .5, .7)} for mode in VARIANTS}
    totals = {mode: dict(application_bytes=0, nonpadding_bytes=0, summary_bytes=0,
                         summary_different=0, summary_total=0, feature_different=0,
                         feature_total=0, prediction_max_abs_difference=0.0) for mode in VARIANTS}
    gt_hash = hashlib.sha256()
    used = []
    normal_verified_frames = 0
    with torch.no_grad(), (out / 'frame_audit.jsonl').open('w', encoding='utf-8') as log:
        for index, batch in enumerate(phase1.loader(dataset, config, False)):
            if batch is None:
                continue
            if args.frames and len(used) >= args.frames:
                break
            batch = to_device(batch, config['device'])
            ego = batch['ego']
            sender, receiver, pose = wrapper.extract(ego)
            gt = dataset.post_processor.generate_gt_bbx({'ego': ego}, project_to_ego=False)
            gt_hash.update(gt.detach().cpu().numpy().tobytes())
            used.append(index)
            normal_codes = normal_summaries = normal_prediction = normal_ledger = None
            frame = dict(dataset_index=index, variants={})
            for variant in VARIANTS:
                codec.feedback_variant = variant
                codec.frame_index = index
                fused = codec(sender, receiver, pose)
                pred = wrapper.detect(fused)
                ledger = codec.last_ledger
                if variant == 'normal':
                    normal_codes = [value.copy() for value in codec.feature_codes]
                    normal_summaries = [value.copy() for value in codec.summary_codes]
                    normal_prediction = {name: value.clone() for name, value in pred.items()}
                    normal_ledger = ledger
                    # All validation frames must reproduce the unchanged codec,
                    # including final predictions, not merely shape compatibility.
                    original_fused = original(sender, receiver, pose)
                    for actual, expected in zip(fused, original_fused):
                        if not torch.equal(actual, expected):
                            raise AssertionError('Normal audit path differs from original codec')
                    original_pred = wrapper.detect(original_fused)
                    if any(not torch.equal(pred[name], original_pred[name]) for name in pred):
                        raise AssertionError('Normal audit predictions differ')
                    if ledger != original.last_ledger:
                        raise AssertionError('Normal audit accounting differs')
                    normal_verified_frames += 1
                if ledger != normal_ledger:
                    raise AssertionError('Intervention changed communication accounting')
                summary_change = code_difference(codec.summary_codes, normal_summaries)
                feature_change = code_difference(codec.feature_codes, normal_codes)
                pred_change = max(float((value - normal_prediction[name]).abs().max())
                                  for name, value in pred.items())
                aggregate = totals[variant]
                aggregate['application_bytes'] += ledger['transmitted_application_bytes']
                aggregate['nonpadding_bytes'] += ledger['message_bytes']
                aggregate['summary_bytes'] += ledger['by_kind']['summary']
                aggregate['summary_different'] += summary_change['different_codes']
                aggregate['summary_total'] += summary_change['total_codes']
                aggregate['feature_different'] += feature_change['different_codes']
                aggregate['feature_total'] += feature_change['total_codes']
                aggregate['prediction_max_abs_difference'] = max(aggregate['prediction_max_abs_difference'], pred_change)
                # Keep reference copies above: legacy postprocessing may normalize outputs.
                boxes, scores = dataset.post_processor.post_process({'ego': ego}, {'ego': pred},
                    confidence_beta=dataset.confidence_beta, confidence_threshold=dataset.confidence_threshold)
                for iou in stats[variant]:
                    eval_utils.caluclate_tp_fp(boxes, scores, gt, stats[variant], iou)
                frame['variants'][variant] = dict(summary_change=summary_change,
                    feature_change=feature_change, prediction_max_abs_difference=pred_change, ledger=ledger)
            log.write(json.dumps(frame) + '\n')
            if len(used) % 200 == 0:
                print('Completed:', len(used), flush=True)
    if not used:
        raise RuntimeError('No eligible validation pairs')
    comparison = {}
    for variant in VARIANTS:
        folder = out / variant
        folder.mkdir()
        ap = eval_utils.eval_final_results(stats[variant], str(folder), infer_info=variant)
        aggregate = totals[variant]
        comparison[variant] = dict(frames=len(used), gt_sha256=gt_hash.hexdigest(),
            ap30=ap[0], ap50=ap[1], ap70=ap[2],
            mean_application_bytes=aggregate['application_bytes'] / len(used),
            mean_nonpadding_bytes=aggregate['nonpadding_bytes'] / len(used),
            mean_feedback_bytes=aggregate['summary_bytes'] / len(used),
            summary_changed_fraction=aggregate['summary_different'] / aggregate['summary_total'],
            feature_changed_fraction=aggregate['feature_different'] / aggregate['feature_total'],
            prediction_max_abs_difference=aggregate['prediction_max_abs_difference'])
    reference_check = 'NOT_PROVIDED'
    if args.reference_json:
        reference = json.loads(args.reference_json.read_text(encoding='utf-8'))['conditional']
        current = comparison['normal']
        if current['frames'] != reference['frames'] or current['gt_sha256'] != reference['gt_sha256']:
            raise AssertionError('Normal path frame count/GT differ from saved validation reference')
        if any(abs(current[key] - reference[key]) > 1e-7 for key in ('ap30', 'ap50', 'ap70', 'mean_application_bytes')):
            raise AssertionError('Normal path AP/accounting differ from saved validation reference')
        reference_check = 'MATCHED'
    if any(not torch.equal(value.detach().cpu(), codec_before[key]) for key, value in codec.state_dict().items()):
        raise AssertionError('Codec weights changed during evaluation')
    if phase1.source_hashes(args.upstream_root) != source_before:
        raise AssertionError('Original perception source changed')
    if phase1.sha(checkpoint) != checkpoint_hash:
        raise AssertionError('Training checkpoint changed during audit')
    result = dict(status='FROZEN_FEEDBACK_AUDIT_COMPLETED', results=comparison,
                  normal_bitwise_verified_frames=normal_verified_frames,
                  normal_reference_check=reference_check, sample_indices=used,
                  limitations='Counterfactual summaries are out-of-distribution interventions, not optimally retrained no-feedback baselines. Feedback bytes remain charged; this is dependence analysis, not communication saving or statistical significance.')
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    for mode, record in comparison.items():
        print(f"{mode}: frames={record['frames']} AP50={record['ap50']:.6f} AP70={record['ap70']:.6f} feature_changed={record['feature_changed_fraction']:.6%}", flush=True)
    print('normal_reference:', reference_check, 'bitwise_verified:', normal_verified_frames, flush=True)
    print('FROZEN_FEEDBACK_AUDIT_COMPLETED', out, flush=True)


if __name__ == '__main__':
    main()
