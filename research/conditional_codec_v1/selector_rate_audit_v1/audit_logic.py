"""Fixed, declared validation operating points; no AP-based threshold selection."""
import math

THRESHOLDS = (0.50, 0.55, 0.60, 0.70)
RATE_TOLERANCE = 0.02  # Reporting convention, not a wireless standard.


def reference_errors(reference, sample_indices, input_hash, rows):
    errors = []
    if sample_indices != reference['sample_indices']:
        errors.append('sample_indices')
    if input_hash != reference['processed_lidar_sha256']:
        errors.append('processed_lidar_sha256')
    expected = reference['results']['semantic_increment']
    for row in rows:
        for key in ('frames', 'gt_sha256'):
            if row[key] != expected[key]:
                errors.append(f"threshold={row['threshold']}:{key}")
    anchor = next(row for row in rows if row['threshold'] == 0.5)
    for key in ('ap30', 'ap50', 'ap70', 'mean_application_bytes', 'mean_feedback_bytes', 'selected_fraction'):
        if not math.isfinite(anchor[key]) or abs(anchor[key]-expected[key]) > 1e-7:
            errors.append('threshold=0.5:'+key)
    return errors


def rate_comparison(summary_row, rows):
    target = summary_row['mean_application_bytes']
    if target <= 0 or not rows:
        raise ValueError('Positive reference bytes and evaluated rows required')
    for row in rows:
        if not all(math.isfinite(row[k]) for k in ('mean_application_bytes', 'ap70', 'threshold')):
            raise ValueError('Nonfinite evaluation result')
    nearest = min(rows, key=lambda row: abs(row['mean_application_bytes']-target))
    mismatch = (nearest['mean_application_bytes']-target)/target
    return dict(reference_with_summary=summary_row, nearest_without_policy_summary=nearest,
                relative_byte_difference=mismatch, near_rate_tolerance=RATE_TOLERANCE,
                rate_status='NEAR_RATE' if abs(mismatch) <= RATE_TOLERANCE else 'NOT_RATE_MATCHED',
                ap70_change_pp=100*(nearest['ap70']-summary_row['ap70']),
                selection_rule='Nearest measured mean application bytes, independent of AP; no interpolation.',
                interpretation='Validation operating points only. Near rate is not exact rate. No test-set/generalization or statistical significance claim.')
