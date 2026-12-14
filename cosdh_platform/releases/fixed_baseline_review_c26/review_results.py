"""Read existing model evidence only; preserve CoSDH and parameter choices."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CASES=[
 ('clean_reference','channel21_complete_channel/los_mcs20/result.json','complete_channel_c21','LOS; all declared messages pass; original effective-rate service'),
 ('feature_erasure','channel20_model_features/nlos_mcs20/result.json','model_channel_c20','NLOS reference erasure on features/feature feedback only; controls and late path unchanged'),
 ('complete_erasure','channel21_complete_channel/nlos_mcs20/result.json','complete_channel_c21','NLOS reference erasure on all declared message classes; original effective-rate service'),
 ('resource_timing','channel23_model_slots/model_run/result.json','model_slots_c23','LOS without TB erasure; shared10PRB slot opportunities replace effective-rate service')]

def check_fixed(records):
    baseline=records[0]
    for record in records:
        for key in ('completed_frames','epoch','gt_sha256','config_sha256','checkpoint_sha256','upstream_source_sha256','imported_sources'):
            if record[key]!=baseline[key]:raise ValueError(('Fixed-baseline evidence mismatch',key))
        for key in ('frame_period_ms','deadline_ms','retry_timeout_ms','max_attempts','udp_datagram_bytes'):
            if record['arguments'][key]!=baseline['arguments'][key]:raise ValueError(('Experiment setting changed',key))
    if baseline['prediction_verified_frames']!=baseline['completed_frames'] or baseline['prediction_max_abs_difference']!=0.:
        raise ValueError('Clean prediction equivalence evidence absent')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);o=p.parse_args()
    loaded=[];hashes={}
    for name,relative,release,label in CASES:
        path=ROOT/'runs'/relative;record=json.loads(path.read_text(encoding='utf8'))
        # Check the experiment's own recorded source files against frozen release.
        for filename,digest in record['new_source_sha256'].items():
            actual=ROOT/'releases'/release/filename
            if hashlib.sha256(actual.read_bytes()).hexdigest()!=digest:raise ValueError(('Recorded evaluator source differs',name,filename))
        loaded.append(record);hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    check_fixed(loaded);baseline=loaded[0];cases=[]
    for (name,relative,release,label),r in zip(CASES,loaded):
        cases.append(dict(case=name,constraint=label,frames=r['completed_frames'],
            ap30=r['ap30'],ap50=r['ap50'],ap70=r['ap70'],
            ap70_change_pp=100*(r['ap70']-baseline['ap70']),inputs=r['deadline_input_counts'],
            recovery_or_timing=r['acceptance_checks'],source_result=relative))
    result=dict(schema='fixed-cosdh-factor-review-v1',fixed_evidence_checked=True,
        fixed=dict(epoch=baseline['epoch'],frames=baseline['completed_frames'],gt_sha256=baseline['gt_sha256'],
            config_sha256=baseline['config_sha256'],checkpoint_sha256=baseline['checkpoint_sha256'],
            upstream_source_sha256=baseline['upstream_source_sha256']),cases=cases,input_sha256=hashes,
        locked_direction='Preserve CoSDH algorithm, weights and original full-FP32 confidence representation. C25 reversible compression stays exploration only; do not insert optimization to repair bad AP.',
        limitations=['Read-only audit of recorded hashes/outputs, not exhaustive verification of every runtime dependency or proof of deployed-system equivalence.',
        'Ten-frame integration evidence only; no full-test statistical/reliability claim.',
        'Original effective-rate and new slot reservation are distinct controlled service assumptions; do not interpret all AP changes as radio attenuation.',
        'NLOS reference cases use lookup-boundary TBLER1, not measured guaranteed failure.',
        'AP differences across feature-only/all-message conditions are contrasts, not additive contributions of individual fusion modules.',
        'Same AP under complete erasure and slot timing does not establish identical detection tensors or identical mechanisms.'])
    lines=['Fixed CoSDH / added communication factors — existing-result review','',
        'Fixed evidence checked: weights, config, GT, primary upstream sources, recorded imported-source manifest, frame count and timing/retry settings.',
        'Experiment-local recorded source hashes match their frozen release files. This is not an exhaustive runtime/repository audit.','']
    for c in cases:
        lines.extend([c['case']+': '+c['constraint'],
            f"AP70={c['ap70']:.8f}; difference versus clean={c['ap70_change_pp']:+.6f} percentage points; inputs={c['inputs']}",''])
    lines.extend(['Observed first-frame mechanism from separate C24 console evidence: full-FP32 confidence transmission26.5..373ms (346.5ms service) under selected10PRB slot policy, exceeding100ms cutoff and delaying later control/late messages.',
        'Do not change compression, threshold, schedule, power or deadline merely to restore AP. Preserve negative outcomes.',
        'C25 compression result excluded from all model baseline comparisons.','',*result['limitations']])
    o.output_dir.mkdir(parents=True,exist_ok=False)
    (o.output_dir/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    (o.output_dir/'factor_review.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('FIXED_COSDH_EVIDENCE_MATCH: frames/GT/weights/config/primary source/timing settings')
    for c in cases:print(c['case'],'AP70:',round(c['ap70'],8),'change_pp:',round(c['ap70_change_pp'],6),'inputs:',c['inputs'])
    print('FIXED_BASELINE_FACTOR_REVIEW_OK',o.output_dir/'factor_review.txt')

if __name__=='__main__':main()
