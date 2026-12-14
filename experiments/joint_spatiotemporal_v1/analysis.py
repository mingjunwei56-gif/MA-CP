"""Fixed-frame factorial summaries; descriptive AP contrasts, no causal claim."""
import math


def validate_results(results, plan, expected_frames):
    if set(results) != {row['name'] for row in plan}:
        raise ValueError('Missing/extra conditions')
    reference = results['clean']
    groups = {}
    for case in plan:
        row = results[case['name']]
        if row['condition'] != case or row['status'] != 'ORIGINAL_COSDH_JOINT_CASE_OK':
            raise ValueError('Condition/status mismatch: '+case['name'])
        if row['completed_frames'] != expected_frames or row['invariant_audit_frames'] != expected_frames:
            raise ValueError('Incomplete frame/audit count: '+case['name'])
        for key in ('gt_sha256', 'frame_indices_sha256'):
            if row[key] != reference[key]:
                raise ValueError('Common frames/GT differ: '+case['name']+':'+key)
        if not all(math.isfinite(row[key]) and 0 <= row[key] <= 1 for key in ('ap30', 'ap50', 'ap70')):
            raise ValueError('Invalid AP')
        age = case['age']
        signature = (row['fixed_inputs_sha256'], row['clean_links_sha256'])
        if age in groups and groups[age] != signature:
            raise ValueError('Same-age pose cases changed inputs/selected links')
        groups[age] = signature
    return dict(common_frames_and_GT=True, identical_inputs_and_links_within_each_age=True,
        scope='Age may change original mixed-time range selection and available historical agents; pose noise cannot change links.')


def summarize(results, plan):
    clean, ego = results['clean']['ap70'], results['ego']['ap70']
    rows = {}
    for name, row in results.items():
        ap = row['ap70']
        rows[name] = dict(ap30=row['ap30'], ap50=row['ap50'], ap70=ap,
            change_vs_clean_pp=100*(ap-clean), change_vs_ego_pp=100*(ap-ego),
            gain_retention=(ap-ego)/(clean-ego) if clean > ego+1e-12 else None,
            at_or_below_ego_point_estimate=ap <= ego)
    cells = {(row['age'], int(row['xy'] > 0), int(row['yaw'] > 0)): results[row['name']]['ap70']
             for row in plan if row['inject']}
    if set(cells) != {(a, x, y) for a in (0, 1) for x in (0, 1) for y in (0, 1)}:
        raise ValueError('Complete 2x2x2 design required')
    contrast = dict(
        age_xy_at_yaw0_pp=100*(cells[1, 1, 0]-cells[1, 0, 0]-cells[0, 1, 0]+cells[0, 0, 0]),
        age_yaw_at_xy0_pp=100*(cells[1, 0, 1]-cells[1, 0, 0]-cells[0, 0, 1]+cells[0, 0, 0]),
        xy_yaw_at_age0_pp=100*(cells[0, 1, 1]-cells[0, 1, 0]-cells[0, 0, 1]+cells[0, 0, 0]),
        age_xy_yaw_three_way_pp=100*(cells[1, 1, 1]-cells[1, 1, 0]-cells[1, 0, 1]-cells[0, 1, 1]
                                   +cells[1, 0, 0]+cells[0, 1, 0]+cells[0, 0, 1]-cells[0, 0, 0]),
        interpretation='Descriptive factorial contrasts of aggregate AP70, in percentage points. A negative pair contrast indicates lower AP than an additive single-factor comparison at that slice. AP is nonlinear; no mechanistic or statistical interaction claim, no monotonicity assumed.')
    return rows, contrast


def check_prior_age(results, prior_folder, read):
    mapping = {'clean': 'clean', 'ego': 'ego', 'zero': 'zero', 'age1_xy0_yaw0': 'age_1'}
    paths = {name: prior_folder/old/'result.json' for name, old in mapping.items()}
    if not all(path.is_file() for path in paths.values()):
        return dict(status='NOT_AVAILABLE', missing=[str(p) for p in paths.values() if not p.is_file()],
                    scope='No previous-data reproduction claim; internal zero and common-input checks still required.')
    errors = []
    for name, path in paths.items():
        old, now = read(path), results[name]
        for key in ('completed_frames', 'gt_sha256', 'frame_indices_sha256'):
            if old[key] != now[key]:
                errors.append(name+':'+key)
        for key in ('ap30', 'ap50', 'ap70'):
            if not math.isfinite(old[key]) or abs(old[key]-now[key]) > 1e-7:
                errors.append(name+':'+key)
    return dict(status='FAILED' if errors else 'MATCHED', errors=errors,
                source=str(prior_folder), tolerance=1e-7)
