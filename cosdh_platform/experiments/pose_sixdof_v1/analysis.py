"""Compare fixed-frame descriptive AP results; no monotonicity assumption."""
import math


def validate(results,plan,count):
    if set(results)!={c['name'] for c in plan}:raise ValueError('Incomplete/extra cases')
    reference=results['clean'];groups={}
    for case in plan:
        row=results[case['name']]
        if row['condition']!=case or row['status']!='ORIGINAL_COSDH_SIXDOF_CASE_OK':raise ValueError('Case/status mismatch')
        if row['completed_frames']!=count or row['invariant_audit_frames']!=count:raise ValueError('Incomplete case')
        if row['seed']!=303 or row['epoch']!=26:raise ValueError('Wrong fixed seed/checkpoint')
        for key in ('gt_sha256','frame_indices_sha256'):
            if row[key]!=reference[key]:raise ValueError('Frame/GT mismatch: '+case['name'])
        if any(not math.isfinite(row[k]) or not 0<=row[k]<=1 for k in ('ap30','ap50','ap70')):raise ValueError('Invalid AP')
        signature=(row['fixed_inputs_sha256'],row['clean_links_sha256']);age=case['age']
        if age in groups and signature!=groups[age]:raise ValueError('Pose injection changed same-age inputs/links')
        groups[age]=signature
    return dict(common_frames_and_GT=True,identical_inputs_and_links_within_each_age=True)


def prior_check(results,path,read):
    if not path.is_file():return dict(status='NOT_AVAILABLE',source=str(path))
    old=read(path);errors=[]
    if old.get('status')!='JOINT_SPATIOTEMPORAL_FULL_OK' or old.get('seed')!=303 or old.get('epoch')!=26:errors.append('prior_suite_status_seed_epoch')
    for k in ('gt_sha256','frame_indices_sha256'):
        if old.get(k)!=results['clean'][k]:errors.append(k)
    if old.get('completed_frames_per_case')!=results['clean']['completed_frames']:errors.append('frames')
    mapping=dict(clean='clean',ego='ego',zero6='zero',legacy_planar='age0_xy0.2_yaw0.5',age1_clean_pose='age1_xy0_yaw0',age1_planar='age1_xy0.2_yaw0.5')
    for name,previous in mapping.items():
        for k in ('ap30','ap50','ap70'):
            value=old.get('cases',{}).get(previous,{}).get(k)
            if value is None or not math.isfinite(value) or abs(value-results[name][k])>1e-7:errors.append(name+':'+k)
    return dict(status='FAILED' if errors else 'MATCHED',errors=errors,source=str(path),AP_tolerance=1e-7)


def summarize(results):
    clean=results['clean']['ap70'];ego=results['ego']['ap70']
    return {name:dict(ap30=r['ap30'],ap50=r['ap50'],ap70=r['ap70'],change_vs_clean_pp=100*(r['ap70']-clean),
        change_vs_ego_pp=100*(r['ap70']-ego),gain_retention=(r['ap70']-ego)/(clean-ego) if clean>ego+1e-12 else None,
        at_or_below_ego_point_estimate=r['ap70']<=ego,path_max=r.get('path_max'),path_changed_frames=r.get('path_changed_frames')) for name,r in results.items()}
