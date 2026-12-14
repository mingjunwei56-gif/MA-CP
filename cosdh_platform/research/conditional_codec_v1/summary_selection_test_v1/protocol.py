"""Locked before test evaluation; no threshold search on the test set."""
import math

SEED = 303
MARGIN_PP = 1.0
CASES = (
    ('dense_conditional', 'dense', None),
    ('summary_selection', 'learned', 0.50),
    ('policy_without_summary', 'learned', 0.55),
)


def assess(rows, complete=True):
    dense = rows['dense_conditional']
    for row in rows.values():
        if row['frames'] != dense['frames'] or row['gt_sha256'] != dense['gt_sha256']:
            raise ValueError('Cases must use identical frames and GT')
        if not all(math.isfinite(row[k]) for k in ('ap70', 'mean_application_bytes')):
            raise ValueError('Nonfinite metrics')
        if not 0 <= row['ap70'] <= 1 or row['mean_application_bytes'] <= 0:
            raise ValueError('Invalid metrics')
    assessments = {}
    for name in ('summary_selection', 'policy_without_summary'):
        row = rows[name]
        drop = 100*(dense['ap70']-row['ap70'])
        saving = 1-row['mean_application_bytes']/dense['mean_application_bytes']
        meets = drop <= MARGIN_PP+1e-10 and saving > 0
        assessments[name] = dict(ap70_drop_vs_dense_pp=drop, net_application_saving_fraction=saving,
            status=('MEETS_ENGINEERING_CRITERION' if meets else 'DOES_NOT_MEET_ENGINEERING_CRITERION') if complete else 'SMOKE_ONLY',
            margin_pp=MARGIN_PP)
    a, b = rows['summary_selection'], rows['policy_without_summary']
    summary_dominates = a['ap70'] >= b['ap70'] and a['mean_application_bytes'] <= b['mean_application_bytes'] and (a['ap70'] > b['ap70'] or a['mean_application_bytes'] < b['mean_application_bytes'])
    control_dominates = b['ap70'] >= a['ap70'] and b['mean_application_bytes'] <= a['mean_application_bytes'] and (b['ap70'] > a['ap70'] or b['mean_application_bytes'] < a['mean_application_bytes'])
    relationship = 'SUMMARY_POINT_DOMINATES' if summary_dominates else 'CONTROL_POINT_DOMINATES' if control_dominates else 'TRADEOFF_OR_TIE'
    return dict(vs_dense=assessments, observed_point_relationship=relationship,
        scope='Point-estimate engineering criterion relative to dense conditional codec, not original CoSDH or statistical equivalence. Control encoder still uses real summary. No inference about complete removal of feedback.')
