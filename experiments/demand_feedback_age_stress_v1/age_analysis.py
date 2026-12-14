"""Descriptive matched-age effects, without enforcing degradation."""
import math
from age_support import MODE_AGES,REFERENCE_MODES
from feedback_analysis import zero_counts,mask_summary,check_reference

def describe(rows):
    native=rows['native_reference']['ap70'];pose=rows['pose_age0']['ap70']
    return dict(groups={name:dict(change_vs_native_pp=100*(r['ap70']-native),change_vs_pose_age0_pp=100*(r['ap70']-pose)) for name,r in rows.items()},
        adjacent_age_changes_pp={str(age):100*(rows['joint_age'+str(age)]['ap70']-rows['pose_age0' if age==1 else 'joint_age'+str(age-1)]['ap70']) for age in (1,2,3,4)},
        interpretation='One seed, matched samples and identical per-frame pose-error draws across ages; descriptive AP differences only. No significance, monotonicity or device latency claim.')

def validate_stress(report):
    if report['status']!='DEMAND_STRESS_EVALUATE_OK' or report['reference_status']!='MATCHED' or report['reference_errors']:raise ValueError('Completed matched stress reference required')
    if (report['completed_frames'],report['epoch'],report['seed'])!=(2090,26,303):raise ValueError('Wrong stress reference frame set/checkpoint/seed')
    profiles=report['settings']['profiles']
    if not any(p['tag']=='t2_r5' and p['translation_std_m_each']==2 and p['rotation_std_deg_each']==5 for p in profiles):raise ValueError('Missing2m/5deg stress reference')
    if report['settings']['feedback_age_frames']!=1:raise ValueError('Stress source must use age1')
    for key in ('pose_t2_r5','joint_t2_r5','native_reference','zero_identity','ego'):
        if report['results'][key]['frames']!=2090:raise ValueError('Incomplete reference case')
        if any(not math.isfinite(report['results'][key][metric]) for metric in ('ap30','ap50','ap70')):raise ValueError('Nonfinite reference AP')

def compare_stress(report,prior,full):
    if not full:return []
    errors=[]
    for field in ('gt_sha256','frame_indices_sha256','fixed_inputs_sha256','clean_links_sha256'):
        if report[field]!=prior[field]:errors.append('stress:'+field)
    for name,old in dict(native_reference='native_reference',zero_identity='zero_identity',ego='ego',**REFERENCE_MODES).items():
        for metric in ('ap30','ap50','ap70'):
            value=report['results'][name][metric]
            if not math.isfinite(value) or abs(value-prior['results'][old][metric])>1e-7:errors.append('stress:'+name+':'+metric)
    return errors
