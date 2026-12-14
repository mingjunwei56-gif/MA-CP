"""Reference checks and descriptive stage-specific pose-oracle differences."""
import math


def check_references(rows, prior, indices, input_hash, links_hash, partial):
    expected = prior['age1_xy0.2_yaw0.5']
    errors = []
    if partial:
        return errors
    reference_frames = expected['completed_frames']
    for name, row in rows.items():
        if row['frames'] != reference_frames or row['gt_sha256'] != expected['gt_sha256'] or row['frame_indices_sha256'] != expected['frame_indices_sha256']:
            errors.append(name+':frames_or_GT')
    if input_hash != expected['fixed_inputs_sha256'] or links_hash != expected['clean_links_sha256']:
        errors.append('joint_input_or_links')
    if len(indices) != reference_frames:
        errors.append('indices_count')
    for name, key in (('native_reference', 'age1_xy0.2_yaw0.5'), ('identity', 'age1_xy0.2_yaw0.5'),
                      ('clean_pose_reference', 'age1_xy0_yaw0'), ('both_oracle', 'age1_xy0_yaw0')):
        for metric in ('ap30', 'ap50', 'ap70'):
            if not math.isfinite(rows[name][metric]) or abs(rows[name][metric]-prior[key][metric]) > 1e-7:
                errors.append(name+':'+metric)
    return errors


def summarize(rows, ego_ap70, current_clean_ap70):
    baseline = rows['identity']['ap70']
    clean_pose = rows['clean_pose_reference']['ap70']
    groups = {}
    for name, row in rows.items():
        if not math.isfinite(row['ap70']) or not 0 <= row['ap70'] <= 1:
            raise ValueError('Invalid AP')
        groups[name] = dict(ap70=row['ap70'], change_vs_joint_baseline_pp=100*(row['ap70']-baseline),
            change_vs_ego_pp=100*(row['ap70']-ego_ap70))
    return dict(groups=groups,
        selection_clean_change_pp=100*(rows['selection_oracle']['ap70']-baseline),
        alignment_clean_change_pp=100*(rows['alignment_oracle']['ap70']-baseline),
        both_clean_change_pp=100*(rows['both_oracle']['ap70']-baseline),
        selection_alignment_interaction_pp=100*(rows['both_oracle']['ap70']-rows['selection_oracle']['ap70']-rows['alignment_oracle']['ap70']+baseline),
        remaining_current_clean_gap_after_pose_oracle_pp=100*(current_clean_ap70-clean_pose),
        scope='Fixed age1. Clean historical pose is an offline oracle. Alignment factor includes intermediate feature AND late-box transforms. AP changes are not independent contribution percentages or guaranteed improvements; mask/content coordinate interventions may interact. Does not isolate motion staleness, compression loss or late-box versus feature contributions.')
