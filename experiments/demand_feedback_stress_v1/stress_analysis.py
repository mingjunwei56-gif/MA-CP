import math
from stress_support import profiles
from feedback_analysis import zero_counts,mask_summary,check_reference
from stress_release import HERE,read

def describe(results):
    settings=read(HERE/'settings.json');plan=profiles(settings);native=results['native_reference']['ap70'];ego=results['ego']['ap70']
    groups={name:dict(change_vs_native_pp=100*(row['ap70']-native),change_vs_ego_pp=100*(row['ap70']-ego),
        cooperative_gain_retention=(row['ap70']-ego)/(native-ego) if native>ego+1e-12 else None,profile=plan.get(name)) for name,row in results.items()}
    contrasts={p['tag']:100*(results['joint_'+p['tag']]['ap70']-results['pose_'+p['tag']]['ap70']-results['feedback_age1']['ap70']+results['zero_identity']['ap70']) for p in settings['profiles']}
    return dict(groups=groups,feedback_age_pose_descriptive_contrasts_pp=contrasts,
        interpretation='One seed, shared normalized samples. Descriptive AP differences only; no monotonicity, statistical interaction, significance or device-accuracy claim.')

def validate_weak(weak,settings):
    if weak['status']!='DEMAND_FEEDBACK_EVALUATE_OK' or weak['reference_status']!='MATCHED' or weak['reference_errors']:raise ValueError('Completed matched weak reference required')
    if (weak['completed_frames'],weak['epoch'],weak['seed'])!=(2090,26,303):raise ValueError('Wrong weak frame/checkpoint/seed')
    if weak['settings']['feedback_pose_std']!=settings['feedback_pose_std'] or weak['settings']['feedback_age_frames']!=1:raise ValueError('Wrong weak conditions')

def compare_weak(report,weak,full):
    if not full:return []
    errors=[]
    for field in ('gt_sha256','frame_indices_sha256','fixed_inputs_sha256','clean_links_sha256'):
        if report[field]!=weak[field]:errors.append('weak:'+field)
    for name in ('native_reference','zero_identity','feedback_age1','ego'):
        for key in ('ap30','ap50','ap70'):
            v=weak['results'][name][key]
            if not math.isfinite(v) or abs(report['results'][name][key]-v)>1e-7:errors.append('weak:'+name+':'+key)
    return errors
