"""Extra descriptive checks using downloaded packets and recorded transforms only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from analyze_existing import analyze, read, sha
from anchors import decode_summary
from registration import matrix


def review(source):
    report,_,_=analyze(source)
    rows=[json.loads(x) for x in (source/'frames.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    provenance=read(source/'provenance.json')
    descriptors=[]
    checked=set()
    for row in rows:
        if row['condition']!='clean_age0':
            continue
        key=(row['frame'],row['receiver_id'])
        if key in checked:
            continue
        checked.add(key)
        path=source/f"clean_age0_frame{row['frame']}_summary.bin"
        _,_,d=decode_summary(path.read_bytes(),receiver_id=row['receiver_id'],frame=row['frame'],feature_id=provenance['feature_id'])
        distances=np.linalg.norm(d[:,None,:]-d[None,:,:],axis=2)
        np.fill_diagonal(distances,np.inf)
        eigen=np.linalg.svd(d-d.mean(axis=0),compute_uv=False)**2
        prob=eigen[eigen>0]/eigen.sum() if eigen.sum()>0 else np.empty(0)
        descriptors.append(dict(frame=row['frame'],receiver_id=row['receiver_id'],count=len(d),
            unique_quantized_descriptors=len(np.unique(d,axis=0)),
            median_pairwise_l2=float(np.median(distances[np.isfinite(distances)])),
            median_nearest_l2=float(np.median(np.min(distances,axis=1))),
            centered_variance_effective_rank=float(np.exp(-np.sum(prob*np.log(prob)))) if len(prob) else 0.))
    by={c:{(r['frame'],r['sender_id'],r['receiver_id']):r for r in rows if r['condition']==c} for c in ('clean_age0','noisy_age0')}
    paired=[]
    for key in sorted(set(by['clean_age0'])&set(by['noisy_age0'])):
        a,b=(by[c][key] for c in ('clean_age0','noisy_age0'))
        ta=matrix(a['decoded_delta'])@np.array(a['initial_transform'])
        tb=matrix(b['decoded_delta'])@np.array(b['initial_transform'])
        theta=lambda t:np.arctan2(t[1,0],t[0,0])
        angle=(theta(ta)-theta(tb)+np.pi)%(2*np.pi)-np.pi
        paired.append(dict(frame=key[0],sender_id=key[1],receiver_id=key[2],
            clean_accepted=a['registration']['accepted'],noisy_accepted=b['registration']['accepted'],
            corrected_transform_xy_difference_m=float(np.linalg.norm(ta[:2,3]-tb[:2,3])),
            corrected_transform_yaw_difference_deg=float(abs(np.degrees(angle))),
            clean_xy_after_m=a['metric_after']['xy_m'],noisy_xy_after_m=b['metric_after']['xy_m'],
            clean_rmse_improvement_m=a['registration']['rmse_before_m']-a['registration']['rmse_after_m'],
            noisy_rmse_improvement_m=b['registration']['rmse_before_m']-b['registration']['rmse_after_m']))
    report.update(receiver_descriptor_diagnostics=descriptors,clean_noisy_corrected_transform_pairs=paired,
        descriptor_scope='Receiver-only characterization. Uniqueness/effective rank are not a calibrated cross-view matching quality or proof of descriptor collapse.',
        corrected_transform_scope='Computed from recorded initial transforms and decoded deltas; near equality of estimates does not prove identical correspondences.')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    source=args.input_dir.resolve()
    report=review(source)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report['review_script_sha256']=sha(Path(__file__))
    (args.output_dir/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for row in report['clean_noisy_corrected_transform_pairs']:
        print('frame',row['frame'],'corrected_clean/noisy_difference_m_deg:',row['corrected_transform_xy_difference_m'],row['corrected_transform_yaw_difference_deg'])
    d=report['receiver_descriptor_diagnostics']
    print('receiver_descriptor_median_nearest_l2_range:',min(r['median_nearest_l2'] for r in d),max(r['median_nearest_l2'] for r in d))
    print('receiver_descriptor_effective_rank_range:',min(r['centered_variance_effective_rank'] for r in d),max(r['centered_variance_effective_rank'] for r in d))
    print('DOWNLOADED_ANCHOR_REVIEW_OK',args.output_dir/'review.json')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
