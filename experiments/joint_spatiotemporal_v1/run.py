"""Ten fixed original-CoSDH cases; independent subprocesses and one seed303."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import subprocess
import sys

from release import HERE, read, save, verify, check_baseline, sha


@contextmanager
def full_lock(stage):
    if stage != 'full' or os.name != 'posix':
        yield
        return
    import fcntl
    path = HERE/'runs/.full.lock'
    path.parent.mkdir(exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A joint full suite already holds '+str(path))
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()))
        stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'full'), default='smoke')
    parser.add_argument('--upstream-root', type=Path, default=HERE.parents[2]/'CoSDH-main')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--prior-age-run', type=Path, default=HERE.parent/'age_sensitivity_v1/runs/full_20261129_000021')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    manifest = verify()
    settings = read(HERE/'settings.json')
    # Verify files before importing evaluation/data dependencies.
    from joint_dataset import case_plan, load_reference
    from analysis import validate_results, summarize, check_prior_age
    plan = case_plan(settings)
    if args.plan_only:
        print('Original fixed CoSDH; no training; seed303; common scene margin5.')
        for row in plan:
            print(row['name'], row['mode'], 'age_frames:', row['age'], 'xy_std_m:', row['xy'], 'yaw_std_deg:', row['yaw'])
        print('Cases:', len(plan), 'frames/case:', settings['smoke_frames'] if args.stage == 'smoke' else settings['expected_full_frames'])
        return
    if hasattr(os, 'statvfs'):
        fs = os.statvfs(HERE)
        if fs.f_files and fs.f_favail < 250:
            raise RuntimeError('Insufficient free inodes; at least250 required, no evaluation started')
    upstream = args.upstream_root.resolve()
    model = (args.model_dir or upstream/'opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18').resolve()
    baseline = check_baseline(model)
    count = settings['smoke_frames'] if args.stage == 'smoke' else settings['expected_full_frames']
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out = (args.output_dir or HERE/'runs'/f'{args.stage}_{stamp}').resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7',
               MPLBACKEND='Agg', PYTHONHASHSEED='0')
    predictions = load_reference('_joint_prediction_reference', 'age_sensitivity_v1', 'prediction_archive.py')
    with full_lock(args.stage):
        out.mkdir(parents=True, exist_ok=False)
        save(out/'plan.json', dict(stage=args.stage, settings=settings, cases=plan, baseline=baseline,
            release_sha256=manifest, prior_age_run=str(args.prior_age_run.resolve())))
        results = {}
        for case in plan:
            name = case['name']
            print('Running:', name, flush=True)
            command = [sys.executable, '-u', str(HERE/'evaluate.py'), '--upstream-root', str(upstream),
                '--model-dir', str(model), '--case', name, '--frames', str(count if args.stage == 'smoke' else 0),
                '--output-dir', str(out/name)]
            with (out/f'{name}.log').open('x') as log:
                status = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if status:
                raise RuntimeError(f'{name} failed; partial evidence retained: {out/name}.log')
            row = read(out/name/'result.json')
            results[name] = row
            save(out/'partial_results.json', results)
            if name == 'zero':
                predictions.verify_archives(out/'clean/predictions.zip', out/'zero/predictions.zip', count)
            print(f"PASS {name}: frames={row['completed_frames']} AP50={row['ap50']:.6f} AP70={row['ap70']:.6f}", flush=True)
        invariants = validate_results(results, plan, count)
        # Run again at completion, in addition to immediate zero check above.
        predictions.verify_archives(out/'clean/predictions.zip', out/'zero/predictions.zip', count)
        prior = check_prior_age(results, args.prior_age_run.resolve(), read) if args.stage == 'full' else dict(status='SKIPPED_SMOKE')
        prior_files = {}
        if prior['status'] in ('MATCHED', 'FAILED'):
            for name in ('clean', 'ego', 'zero', 'age_1'):
                path = args.prior_age_run.resolve()/name/'result.json'
                prior_files[str(path)] = sha(path)
        cases, interactions = summarize(results, plan)
        verify()
        check_baseline(model)
        summary = dict(status='JOINT_SPATIOTEMPORAL_REFERENCE_FAILED' if prior['status'] == 'FAILED' else 'JOINT_SPATIOTEMPORAL_'+args.stage.upper()+'_OK',
            completed_cases=len(results), completed_frames_per_case=count, seed=settings['seed'], epoch=26,
            gt_sha256=results['clean']['gt_sha256'], frame_indices_sha256=results['clean']['frame_indices_sha256'],
            zero_predictions_verified_frames=count, zero_prediction_arrays_bitwise_equal=True,
            invariants=invariants, prior_age_reference=prior, prior_age_result_sha256=prior_files,
            cases=cases, factorial_contrasts=interactions, scope=settings['scope'], time_basis=settings['time_basis'])
        save(out/'suite_result.json', summary)
        lines = ['Original CoSDH joint spatiotemporal baseline', summary['status'],
                 f'frames/case={count}; seed303; zero bitwise verified={count}', 'prior_age_reference='+prior['status']]
        for name, row in cases.items():
            lines.append(f"{name}: AP70={row['ap70']:.6f}; vs_clean_pp={row['change_vs_clean_pp']:.6f}; vs_ego_pp={row['change_vs_ego_pp']:.6f}")
        lines += [str(interactions), 'Point estimates only; below ego denotes no AP70 cooperative gain, not a safety failure.']
        (out/'conclusions.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        print('zero_bitwise:', count, 'prior_age_reference:', prior['status'], flush=True)
        print(summary['status'], out/'suite_result.json', flush=True)
        if prior['status'] == 'FAILED':
            raise AssertionError('Existing age reference differs; evidence retained, do not claim matched baseline')


if __name__ == '__main__':
    main()
