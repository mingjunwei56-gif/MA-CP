"""Descriptive fixed-frame task effects and selection differences."""
def zero_counts():return dict(cells=0,selected=0,baseline_selected=0,flipped=0,missed=0,extra=0,intersection=0,union=0)
def fraction(a,b):return a/b if b else None
def mask_summary(c):
    return dict(**c,selected_fraction=fraction(c['selected'],c['cells']),mask_flip_fraction=fraction(c['flipped'],c['cells']),
        missed_fraction_of_original_selected=fraction(c['missed'],c['baseline_selected']),
        extra_fraction_of_original_unselected=fraction(c['extra'],c['cells']-c['baseline_selected']),
        jaccard=fraction(c['intersection'],c['union']))
def describe(results):
    native=results['native_reference']['ap70'];ego=results['ego']['ap70']
    groups={name:dict(change_vs_native_pp=100*(row['ap70']-native),change_vs_ego_pp=100*(row['ap70']-ego),
        cooperative_gain_retention=(row['ap70']-ego)/(native-ego) if native>ego+1e-12 else None) for name,row in results.items()}
    contrast=100*(results['feedback_joint']['ap70']-results['feedback_pose']['ap70']-results['feedback_age1']['ap70']+results['zero_identity']['ap70'])
    return dict(groups=groups,feedback_age_pose_descriptive_contrast_pp=contrast,
        interpretation='Single seed point estimates; AP is nonlinear. No statistical interaction, monotonicity or additive causal attribution claimed. Mask disagreement is not ground-truth task utility.')

def check_reference(results,prior,indices_sha,input_sha,link_sha,gt_sha,full):
    errors=[]
    if full:
        for name,previous in (('native_reference','clean'),('ego','ego')):
            old=prior[previous];row=results[name]
            for key,now in (('completed_frames',row['frames']),('gt_sha256',gt_sha),('frame_indices_sha256',indices_sha),('fixed_inputs_sha256',input_sha),('clean_links_sha256',link_sha)):
                if old[key]!=now:errors.append(name+':'+key)
            for key in ('ap30','ap50','ap70'):
                if abs(row[key]-old[key])>1e-7:errors.append(name+':'+key)
    return errors
