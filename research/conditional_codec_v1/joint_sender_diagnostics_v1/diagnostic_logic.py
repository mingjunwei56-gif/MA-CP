"""Counterfactual all-open masks; descriptive differences, not causal attribution."""
import math

CASES = (
    ('dense_reference', None, None),
    ('separate_sparse', 'separate', 'learned'),
    ('separate_dense', 'separate', 'dense'),
    ('shared_sparse', 'shared', 'learned'),
    ('shared_dense', 'shared', 'dense'),
)
SPARSE_THRESHOLD = 0.50
NEW_STAGE_MARGIN_PP = 2.0


def check_reference(old, rows, indices, input_hash):
    errors = []
    if indices != old['sample_indices']:
        errors.append('sample_indices')
    if input_hash != old['processed_lidar_sha256']:
        errors.append('processed_lidar_sha256')
    mapping = {'dense_reference': 'dense_reference', 'separate_sparse': 'separate_0.50', 'shared_sparse': 'shared_0.50'}
    for name, prior_name in mapping.items():
        a, b = rows[name], old['results'][prior_name]
        for key in ('frames', 'gt_sha256'):
            if a[key] != b[key]:
                errors.append(name+':'+key)
        for key in ('ap30', 'ap50', 'ap70', 'mean_application_bytes', 'mean_feedback_bytes', 'selected_fraction'):
            if not math.isfinite(a[key]) or abs(a[key]-b[key]) > 1e-7:
                errors.append(name+':'+key)
    return errors


def diagnose(rows):
    reference = rows['dense_reference']
    for name, row in rows.items():
        if row['frames'] != reference['frames'] or row['gt_sha256'] != reference['gt_sha256']:
            raise ValueError('Diagnostic cases must share frames and GT')
        if not all(math.isfinite(row[key]) for key in ('ap70', 'mean_application_bytes')) or not 0 <= row['ap70'] <= 1 or row['mean_application_bytes'] <= 0:
            raise ValueError('Invalid diagnostic metrics')
        if name.endswith('_dense') and row['selected_fraction'] != 1.0:
            raise ValueError('All-open diagnostic did not select all positions')
    output = {}
    for architecture in ('separate', 'shared'):
        dense, sparse = rows[architecture+'_dense'], rows[architecture+'_sparse']
        total_drop = 100*(reference['ap70']-sparse['ap70'])
        output[architecture] = dict(
            old_dense_minus_joint_dense_pp=100*(reference['ap70']-dense['ap70']),
            joint_dense_minus_sparse_pp=100*(dense['ap70']-sparse['ap70']),
            total_drop_vs_old_dense_pp=total_drop,
            sparse_saving_vs_old_dense_fraction=1-sparse['mean_application_bytes']/reference['mean_application_bytes'],
            sparse_meets_new_2pp_point_estimate_margin=total_drop <= NEW_STAGE_MARGIN_PP+1e-10,
            full_open_improves_ap70=dense['ap70'] > sparse['ap70'])
    return dict(architectures=output, new_stage_margin_pp=NEW_STAGE_MARGIN_PP,
        scope='Descriptive changes using fixed trained weights. All-open masks may be outside sparse-training distribution; not a guaranteed upper bound or pure causal attribution. New 2-pp engineering margin does not alter earlier 1-pp decisions. No proof that dropped cells were already observed by receiver.')
