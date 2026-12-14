"""Exact algebra on existing fitted pairs, no estimator/RANSAC changes."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from analyze_positions import analyze,support_records,bias_summary
from registration import project


def review(source):
    source=Path(source).resolve();analysis,_=analyze(source)
    decomposed=[];grounding=[]
    for method in ('bev_reference','bev_supported','geometry_position'):
        folder=source/method
        records=[json.loads(x) for x in (folder/'capture_frames.jsonl').read_text(encoding='utf-8').splitlines()]
        support=support_records(folder) if method=='geometry_position' else None
        with ZipFile(folder/'correspondences.zip') as archive:
            for row in records:
                with np.load(BytesIO(archive.read(row['arrays_member'])),allow_pickle=False) as a:
                    mask=a['actual_refit_inlier_mask'];matches=a['matches']
                    if not mask.any():continue
                    m=matches[mask];s=a['sx'][m[:,0]];b=a['tx'][m[:,1]]
                    truth=a['evaluation_only_clean_transform'];estimated=a['actual_decoded_corrected_transform']
                    anchor_residual=(b-project(s,truth)).mean(0)
                    rotation_lever=(truth[:2,:2]-estimated[:2,:2])@s.mean(0)
                    fitted_residual=(b-project(s,estimated)).mean(0)
                    error=estimated[:2,3]-truth[:2,3]
                    if not np.allclose(anchor_residual+rotation_lever-fitted_residual,error,atol=1e-8,rtol=1e-10):
                        raise AssertionError('Translation decomposition does not reproduce actual error')
                    ctx=row['context']
                    decomposed.append(dict(method=method,condition=ctx['condition'],frame=ctx['frame'],accepted=row['registration']['accepted'],
                        true_pose_anchor_residual_mean=anchor_residual.tolist(),rotation_lever_term=rotation_lever.tolist(),
                        remaining_fitted_residual_mean=fitted_residual.tolist(),actual_translation_error=error.tolist()))
                    if method!='geometry_position':continue
                    key=(ctx['condition'],ctx['frame'])
                    source_support=support[(*key,ctx['sender_id'])][1];target_support=support[(*key,ctx['receiver_id'])][1]
                    source_base=source_support['original_xy'][m[:,0]];target_base=target_support['original_xy'][m[:,1]]
                    source_geo=source_support['geometry_xy'][m[:,0]];target_geo=target_support['geometry_xy'][m[:,1]]
                    base_residual=target_base-project(source_base,truth)
                    geo_residual=target_geo-project(source_geo,truth)
                    relative_shift=(target_geo-target_base)-(source_geo-source_base)@truth[:2,:2].T
                    if not np.allclose(geo_residual-base_residual,relative_shift,atol=1e-10,rtol=1e-10):
                        raise AssertionError('Fixed-pair grounding algebra differs')
                    grounding.append(dict(condition=ctx['condition'],frame=ctx['frame'],accepted=row['registration']['accepted'],
                        pairs=len(m),base_coordinate_mean_true_residual=base_residual.mean(0).tolist(),
                        grounded_coordinate_mean_true_residual=geo_residual.mean(0).tolist(),
                        induced_relative_grounding_shift_mean=relative_shift.mean(0).tolist(),
                        scope='Same geometry-method original fit pairs, raw receiver coordinates. Does not reuse the control-method consensus or refit either pose.'))
    means={}
    for method in ('bev_reference','bev_supported','geometry_position'):
        means[method]={}
        for condition in ('clean_age0','noisy_age0'):
            rows=[r for r in decomposed if r['method']==method and r['condition']==condition and r['accepted']]
            means[method][condition]=dict(accepted_frames=len(rows),**{name:np.mean([r[name] for r in rows],axis=0).tolist() if rows else None
                for name in ('true_pose_anchor_residual_mean','rotation_lever_term','remaining_fitted_residual_mean','actual_translation_error')})
    grounding_means={condition:dict(accepted_frames=sum(r['accepted'] for r in grounding if r['condition']==condition),
        induced_relative_shift=bias_summary([r['induced_relative_grounding_shift_mean'] for r in grounding if r['condition']==condition and r['accepted']]))
        for condition in ('clean_age0','noisy_age0')}
    return dict(status='DOWNLOADED_POSITION_BIAS_REVIEW_OK',source=str(source),source_sha256=analysis['source_sha256'],
        recomputed_results=analysis['recomputed_results'],summaries=analysis['summaries'],
        exact_translation_decomposition=decomposed,accepted_frame_component_means=means,
        fixed_geometry_pair_grounding=grounding,fixed_geometry_pair_grounding_means=grounding_means,
        scope='Existing60 recorded agent frames. Exact algebraic identities, not independent causal shares or a new correction. Different methods may use different fit pairs. No model, optimizer, RANSAC, gate selection or training executed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    report=review(args.input_dir);args.output_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for method,conditions in report['accepted_frame_component_means'].items():
        for condition,row in conditions.items():print(method,condition,'accepted:',row['accepted_frames'],'anchor_residual:',row['true_pose_anchor_residual_mean'],'rotation_lever:',row['rotation_lever_term'])
    print(report['status'],args.output_dir/'review.json')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
