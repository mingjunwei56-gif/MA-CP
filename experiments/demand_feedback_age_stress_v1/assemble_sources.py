"""One-time source assembly from immutable sibling templates; no server execution."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'demand_feedback_stress_v1'
BASE=HERE.parent/'demand_feedback_sensitivity_v1'

def replace(text,old,new):
    if text.count(old)!=1:raise ValueError('Template drift: '+old[:100])
    return text.replace(old,new)

def main():
    raise RuntimeError('Legacy assembler frozen after20261211 CUDA runtime fix. Use build_local.py; do not regenerate patched runtime files.')
    source=(BASE/'evaluate_feedback.py').read_text(encoding='utf-8')
    source=replace(source,'from feedback_release import HERE,ROOT,read,save,sha,verify,check_baseline,source_hashes','from age_support import MODE_AGES,REFERENCE_MODES,validate_plan\nfrom age_release import HERE,ROOT,read,save,sha,verify,check_baseline,source_hashes')
    source=replace(source,'from feedback_analysis import zero_counts,mask_summary,describe,check_reference','from age_analysis import zero_counts,mask_summary,describe,check_reference,validate_stress,compare_stress')
    source=replace(source,";args=parser.parse_args()","\n    parser.add_argument('--stress-run',type=Path,default=HERE.parent/'demand_feedback_stress_v1/runs/all_20261209_201754_406988');args=parser.parse_args()")
    source=replace(source,"manifest=verify();settings=read(HERE/'settings.json')","manifest=verify();settings=read(HERE/'settings.json');validate_plan(settings)")
    source=replace(source,'from feedback_data import FeedbackDataset,tree_hash,common_indices','from age_data import MultiAgeFeedbackDataset,tree_hash,common_indices')
    source=replace(source,'from feedback_intervention import FeedbackIntervention','from age_intervention import AgeStressIntervention as FeedbackIntervention')
    source=replace(source,"prior_dir=args.prior_run.resolve();prior=read(prior_dir/'partial_results.json');suite=read(prior_dir/'suite_result.json')","stress_dir=args.stress_run.resolve()/'evaluate';stress_path=stress_dir/'result.json';stress=read(stress_path);validate_stress(stress)\n    prior_dir=args.prior_run.resolve();prior=read(prior_dir/'partial_results.json');suite=read(prior_dir/'suite_result.json')")
    source=replace(source,"immutable={str(p):sha(p) for p in evidence}","evidence += [stress_path]+[stress_dir/old/'predictions.zip' for old in REFERENCE_MODES.values()]\n    immutable={str(p):sha(p) for p in evidence}")
    source=replace(source,"dataset=FeedbackDataset(base,settings['feedback_age_frames'])","dataset=MultiAgeFeedbackDataset(base,settings['history_ages'])")
    source=replace(source,"previous_ego=0,current_feature_confidence_geometry_and_late=0)","previous_ego=0,previous_pose_age0=0,previous_joint_age1=0,current_feature_confidence_geometry_and_late=0)")
    source=replace(source,"        archives={}\n","        stress_archives={name:stack.enter_context(ZipFile(stress_dir/old/'predictions.zip')) for name,old in REFERENCE_MODES.items()}\n        archives={}\n")
    source=replace(source,"                    counts={str(s):compare_masks", "                    if mode in stress_archives:\n                        compare_arrays(arrays,load_prediction(stress_archives[mode],position),'previous maximum-error '+mode);verified['previous_'+mode]+=1\n                    counts={str(s):compare_masks")
    source=replace(source,"rows[mode]=dict(frames=len(indices),ap30=ap[0],ap50=ap[1],ap70=ap[2],", "rows[mode]=dict(frames=len(indices),age_saved_frames=MODE_AGES.get(mode,0) if mode!='ego' else None,ap30=ap[0],ap50=ap[1],ap70=ap[2],")
    source=replace(source,"previous_ego=len(indices),current_feature_confidence_geometry_and_late=4*len(indices))","previous_ego=len(indices),previous_pose_age0=len(indices),previous_joint_age1=len(indices),current_feature_confidence_geometry_and_late=(len(modes)-2)*len(indices))")
    source=source.replace('DEMAND_FEEDBACK_','DEMAND_AGE_STRESS_')
    source=replace(source,"    save(out/'result.json',report);lines=", "    errors.extend(compare_stress(report,stress,full))\n    if errors:status='DEMAND_AGE_STRESS_REFERENCE_FAILED';report['status']=status;report['reference_status']='FAILED'\n    report['stress_reference']=dict(status='FAILED' if errors else 'MATCHED' if full else 'AGE0_AGE1_PREFIX_BITWISE_MATCHED',source=str(stress_path),sha256=sha(stress_path),mode_mapping=REFERENCE_MODES)\n    save(out/'result.json',report);lines=")
    source=replace(source,"    print(status,out/'result.json',flush=True)","    print('previous_pose_age0/joint_age1_bitwise:',verified['previous_pose_age0'],verified['previous_joint_age1'],'stress_reference:',report['stress_reference']['status'],flush=True)\n    print(status,out/'result.json',flush=True)")
    (HERE/'evaluate_age.py').write_text(source,encoding='utf-8')

    release=(OLD/'stress_release.py').read_text(encoding='utf-8').replace('demand_feedback_stress_v1_20261209.tar.gz','demand_feedback_age_stress_v1_20261210.tar.gz').replace('DEMAND_STRESS_','DEMAND_AGE_STRESS_').replace('Demand stress release/dependency differs','Demand age-stress release/dependency differs')
    (HERE/'age_release.py').write_text(release,encoding='utf-8')
    run=(OLD/'run.py').read_text(encoding='utf-8').replace('from stress_release','from age_release').replace('from stress_support import profiles','from age_support import MODE_AGES,validate_plan').replace('DEMAND_STRESS_','DEMAND_AGE_STRESS_').replace("demand_feedback_sensitivity_v1/runs/all_20261209_174207_239809","demand_feedback_stress_v1/runs/all_20261209_201754_406988").replace('--weak-run','--stress-run').replace('args.weak_run','args.stress_run').replace("str(HERE/'evaluate_stress.py')","str(HERE/'evaluate_age.py')").replace('10 stress modes','8 age-stress modes').replace('Another demand stress suite','Another demand age-stress suite')
    start=run.index("        settings=read(HERE/'settings.json');print('10 modes:")
    end=run.index('\n    preflight();out=',start)
    run=run[:start]+"        settings=read(HERE/'settings.json');validate_plan(settings);print('8 modes:',', '.join(settings['modes']))\n        print('XYZ std2m; roll/yaw/pitch std5deg per axis; noisy demand ages0..4; seed303; smoke10/common2090 frames; current features/boxes clean.');return"+run[end:]
    (HERE/'run.py').write_text(run,encoding='utf-8')
    launch=(OLD/'launch.py').read_text(encoding='utf-8').replace('from stress_release','from age_release').replace('DEMAND_STRESS_','DEMAND_AGE_STRESS_')
    launch=replace(launch,"weak=HERE.parent/'demand_feedback_sensitivity_v1/runs/all_20261209_174207_239809/evaluate'\n    for name in ('result.json','feedback_age1/predictions.zip'):\n        if not (weak/name).is_file():raise FileNotFoundError(weak/name)","stress=HERE.parent/'demand_feedback_stress_v1/runs/all_20261209_201754_406988/evaluate'\n    for name in ('result.json','pose_t2_r5/predictions.zip','joint_t2_r5/predictions.zip'):\n        if not (stress/name).is_file():raise FileNotFoundError(stress/name)")
    launch=launch.replace('10 modes x10 smoke frames, then10 modes x2090','8 modes x10 smoke frames, then8 modes x2090')
    (HERE/'launch.py').write_text(launch,encoding='utf-8')
    (HERE/'status.py').write_text((OLD/'status.py').read_text(encoding='utf-8').replace('demand-feedback stress','demand-feedback age-stress'),encoding='utf-8')
    upload=(OLD/'upload.ps1').read_text(encoding='utf-8').replace('stress_release.py','age_release.py').replace('demand_feedback_stress_v1_20261209','demand_feedback_age_stress_v1_20261210').replace('demand_feedback_stress_v1/launch.py','demand_feedback_age_stress_v1/launch.py').replace('DEMAND_STRESS_','DEMAND_AGE_STRESS_').replace('larger-error demand experiment','demand ages2-4 experiment with fixed2m/5deg pose error')
    (HERE/'upload.ps1').write_text(upload,encoding='utf-8')
    build=(OLD/'build_local.py').read_text(encoding='utf-8').replace('from stress_release','from age_release').replace('from stress_support import REFERENCE','from age_support import STRESS as REFERENCE').replace('test_stress.py','test_age.py').replace('evaluate_stress.py','evaluate_age.py').replace('stress_release.py','age_release.py').replace('DEMAND_STRESS_','DEMAND_AGE_STRESS_').replace("'8 passed'","'12 passed'").replace('plan_modes=10','plan_modes=8')
    start=build.index("    weak=REFERENCE/'downloaded/")
    end=build.index("    save(HERE/'local_validation.json'",start)
    build=build[:start]+build[end:]
    build=build.replace(',weak_result_sha256=sha(weak)','').replace("REFERENCE/'feedback_release.py'","REFERENCE/'stress_release.py'")
    (HERE/'build_local.py').write_text(build,encoding='utf-8')
    print('AGE_STRESS_SOURCES_ASSEMBLED')
if __name__=='__main__':main()
