"""Read completed evidence only. No model loading, training, or simulation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

MODES=('native_reference','zero_identity','feedback_pose','feedback_age1','feedback_joint','ego')
def ratio(a,b):return a/b if b else None
def percent(value):return 'N/A' if value is None else f'{100*value:.4f}%'

def inspect(data):
    if data['status']!='DEMAND_FEEDBACK_EVALUATE_OK' or data['reference_status']!='MATCHED' or data['reference_errors']:raise ValueError('Completed matched full evaluation required')
    if (data['completed_frames'],data['epoch'],data['seed'])!=(2090,26,303):raise ValueError('Unexpected frame/checkpoint/seed')
    n=data['completed_frames'];verified=data['verified_frames']
    if verified!=dict(zero_identity=n,previous_clean=n,previous_ego=n,current_feature_confidence_geometry_and_late=4*n):raise ValueError('Incomplete isolation/identity audits')
    settings=data['settings']
    expected_std=dict(x=.2,y=.2,z=.2,roll=.5,yaw=.5,pitch=.5)
    if settings['schema']!='original-cosdh-demand-feedback-v1' or settings['feedback_age_frames']!=1 or settings['feedback_pose_std']!=expected_std:raise ValueError('Unexpected feedback conditions')
    rows=data['results']
    if set(rows)!=set(MODES):raise ValueError('Missing/extra modes')
    for name,row in rows.items():
        if row['frames']!=n or any(not math.isfinite(row[k]) or not 0<=row[k]<=1 for k in ('ap30','ap50','ap70')):raise ValueError('Invalid frame/AP: '+name)
        if name=='ego':continue
        mask=row['selection'];demand=row['demand']
        keys=('cells','selected','baseline_selected','flipped','missed','extra','intersection','union')
        if any(not isinstance(mask[k],int) or mask[k]<0 for k in keys):raise ValueError('Invalid selection counts')
        if mask['flipped']!=mask['missed']+mask['extra'] or mask['selected']!=mask['baseline_selected']-mask['missed']+mask['extra']:raise ValueError('Selection count identity failed')
        if mask['intersection']!=mask['baseline_selected']-mask['missed'] or mask['union']!=mask['baseline_selected']+mask['extra'] or mask['union']>mask['cells']:raise ValueError('Selection set identities failed')
        if not 0<=demand['flipped']<=demand['cells'] or not 0<=demand['outside']<=demand['cells']:raise ValueError('Invalid demand counts')
        if name in ('native_reference','zero_identity') and (mask['flipped'] or demand['flipped'] or demand['outside']):raise ValueError('Zero/native changed')
        for field in ('cells','baseline_selected'):
            if mask[field]!=rows['native_reference']['selection'][field]:raise ValueError('Compared grid population differs')
    for key in ('ap30','ap50','ap70'):
        if rows['zero_identity'][key]!=rows['native_reference'][key]:raise ValueError('Zero/reference AP differ')
    native=rows['native_reference']['ap70'];lines=['DEMAND_FEEDBACK_RESULT_ARTIFACT_CHECK_OK',f'frames={n}; epoch26; seed303; zero/prior clean/prior ego bitwise={n}',
        'Feedback age:1 saved observation; xyz std0.2m each; roll/yaw/pitch std0.5deg each.']
    measurements={}
    for name in MODES:
        row=rows[name];change=100*(row['ap70']-native);lines.append(f'{name}: AP70={row["ap70"]:.6f} change_pp={change:+.6f}')
    for name in ('feedback_pose','feedback_age1','feedback_joint'):
        row=rows[name];mask=row['selection'];demand=row['demand']
        values=dict(demand_flip_fraction=ratio(demand['flipped'],demand['cells']),demand_outside_fraction=ratio(demand['outside'],demand['cells']),
            final_mask_flip_fraction=ratio(mask['flipped'],mask['cells']),selected_fraction=ratio(mask['selected'],mask['cells']),
            missed_fraction_of_original_selected=ratio(mask['missed'],mask['baseline_selected']),extra_fraction_of_original_unselected=ratio(mask['extra'],mask['cells']-mask['baseline_selected']))
        measurements[name]=values
        lines.append(f'{name}: demand_flip={percent(values["demand_flip_fraction"])} outside={percent(values["demand_outside_fraction"])} mask_flip={percent(values["final_mask_flip_fraction"])} selected={percent(values["selected_fraction"])} missed={percent(values["missed_fraction_of_original_selected"])} extra={percent(values["extra_fraction_of_original_unselected"])}')
    lines += ['Near-unchanged AP applies only to this isolated demand-feedback setup. Demand/mask disagreement is not ground-truth task utility.',
        'Large demand changes can be filtered out by supply matching; large final-mask changes with stable AP still do not identify object utility or the contribution of late fusion.',
        'Single seed and tested levels only; no significance, universal robustness, compensation gain or radio-performance claim. No additional inference performed.']
    return lines,measurements

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--result',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    data=json.loads(args.result.read_text(encoding='utf-8'));lines,measurements=inspect(data);args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'evidence_review.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    review=dict(status='DEMAND_FEEDBACK_RESULT_ARTIFACT_CHECK_OK',source_result=str(args.result.resolve()),source_sha256=hashlib.sha256(args.result.read_bytes()).hexdigest(),
        measurements=measurements,scope='Read-only offline review of reported full evidence; no new perception/network experiment.')
    (args.output_dir/'evidence_review.json').write_text(json.dumps(review,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('\n'.join(lines[:12]));print('Review:',args.output_dir/'evidence_review.txt')

if __name__=='__main__':main()
