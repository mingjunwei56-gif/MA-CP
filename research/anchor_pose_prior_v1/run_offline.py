"""Same recorded BEV-supported matches/gate, fixed priors in clean/noisy cases."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict,replace
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import statistics
import sys
from zipfile import ZipFile,ZIP_STORED

import numpy as np
from prior_solver import Config,solve

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
sys.path.insert(0,str(RESEARCH/'anchor_position_v1/analysis_v1'))
from analyze_positions import analyze as verify_evidence
from anchors import encode_correction,decode_correction
from registration import matrix,SETTINGS
from analyze_correspondences import error
from position_release import sha

METHODS=('identity_same_protocol','original_svd','prior_independent','prior_shared_bias')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();root=args.input_dir.resolve()
    evidence,_=verify_evidence(root)
    folder=root/'bev_supported'
    records=[json.loads(x) for x in (folder/'capture_frames.jsonl').read_text(encoding='utf-8').splitlines()]
    config=Config() # Fixed for BOTH clean/noisy; never inferred from true errors.
    out=args.output_dir or HERE/'runs'/('offline_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    with ZipFile(folder/'correspondences.zip') as source,ZipFile(out/'correction_packets.zip','x',compression=ZIP_STORED) as packets:
        for index,record in enumerate(records):
            ctx=record['context'];audit=record['registration'];condition=ctx['condition']
            with np.load(BytesIO(source.read(record['arrays_member'])),allow_pickle=False) as a:
                initial=a['initial'].copy();m=a['matches'];mask=a['actual_refit_inlier_mask']
                # Only captured source/target correspondences and INITIAL noisy
                # pose are passed to solver. Truth is read after decisions.
                proposals={}
                if mask.any():
                    sx=a['sx'][m[mask,0]];tx=a['tx'][m[mask,1]]
                    proposals['prior_independent']=solve(sx,tx,initial,replace(config,shared_bias_std_m=0.))
                    proposals['prior_shared_bias']=solve(sx,tx,initial,config)
                feedback=(folder/f'{condition}_frame{ctx["frame"]}_summary.bin').read_bytes()
                original_packet=source.read(record['actual_correction_packet_member'])
                original_delta=decode_correction(original_packet,feedback,sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],frame=ctx['frame'])
                for method in METHODS:
                    proposed=proposals.get(method)
                    if method=='identity_same_protocol':delta=np.zeros(3);reason='identity_reference'
                    elif method=='original_svd':delta=original_delta.copy();reason=audit['reason']
                    elif not audit['accepted']:
                        delta=np.zeros(3);reason='original_gate_fallback'
                    elif proposed is None:
                        delta=np.zeros(3);reason='no_original_fit'
                    else:
                        delta=np.array(proposed['left_delta'])
                        if np.linalg.norm(delta[:2])>SETTINGS['max_delta_translation_m'] or abs(np.degrees(delta[2]))>SETTINGS['max_delta_yaw_deg']:
                            delta=np.zeros(3);reason='original_correction_limit'
                        else:reason='prior_update_with_original_gate'
                    packet=encode_correction(delta,feedback,sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],frame=ctx['frame'])
                    decoded=decode_correction(packet,feedback,sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],frame=ctx['frame'])
                    corrected=matrix(decoded)@initial
                    if method=='original_svd' and (packet!=original_packet or not np.array_equal(corrected,a['actual_decoded_corrected_transform'])):
                        raise AssertionError('Original correction packet/transform not reproduced')
                    # Evaluation-only, after proposal, gate and serialized action.
                    truth=a['evaluation_only_clean_transform']
                    before,after=error(initial,truth),error(corrected,truth)
                    row=dict(method=method,condition=condition,frame=ctx['frame'],sender_id=ctx['sender_id'],receiver_id=ctx['receiver_id'],
                        original_gate_accepted=audit['accepted'],reason=reason,applied_nonzero=bool(np.any(decoded!=0)),
                        before=before,after=after,decoded_left_delta=decoded.tolist(),proposal=proposed,
                        summary_bytes=len(feedback),correction_bytes=len(packet))
                    rows.append(row);packets.writestr(f'{index:06d}_{method}.bin',packet)
    results={}
    for method in METHODS:
        results[method]={}
        for condition in ('clean_age0','noisy_age0'):
            part=[r for r in rows if r['method']==method and r['condition']==condition]
            results[method][condition]=dict(agent_frames=len(part),applied=sum(r['applied_nonzero'] for r in part),
                reasons=dict(Counter(r['reason'] for r in part)),
                xy_before_m=statistics.mean(r['before']['xy_m'] for r in part),xy_after_m=statistics.mean(r['after']['xy_m'] for r in part),
                yaw_before_deg=statistics.mean(r['before']['yaw_deg'] for r in part),yaw_after_deg=statistics.mean(r['after']['yaw_deg'] for r in part),
                translation_improved=sum(r['after']['xy_m']<r['before']['xy_m']-1e-9 for r in part),
                translation_worsened=sum(r['after']['xy_m']>r['before']['xy_m']+1e-9 for r in part),
                yaw_improved=sum(r['after']['yaw_deg']<r['before']['yaw_deg']-1e-9 for r in part),yaw_worsened=sum(r['after']['yaw_deg']>r['before']['yaw_deg']+1e-9 for r in part),
                mean_same_protocol_application_bytes=statistics.mean(r['summary_bytes']+r['correction_bytes'] for r in part))
    for name,digest in evidence['source_sha256'].items():
        if sha(root/name)!=digest:raise AssertionError('Original evidence changed')
    report=dict(status='FIXED_PRIOR_OFFLINE_COMPLETED',config=asdict(config),results=results,
        source=str(root),source_sha256=evidence['source_sha256'],
        code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        scope='Same20 recorded BEV-supported agent frames; fixed original correspondences/refit masks and original acceptance eligibility. Explicit nominal priors SAME in clean/noisy. Not calibrated uncertainty, new summary, AP or end-to-end deployment. Actual new correction packets serialized; coefficients assumed preprovisioned, new dynamic covariance/config signaling not modeled. Identity retains same protocol for isolation, not a zero-communication architecture.')
    (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (out/'frames.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf-8')
    flat=[dict(method=r['method'],condition=r['condition'],frame=r['frame'],reason=r['reason'],
        xy_before_m=r['before']['xy_m'],xy_after_m=r['after']['xy_m'],yaw_before_deg=r['before']['yaw_deg'],yaw_after_deg=r['after']['yaw_deg']) for r in rows]
    with (out/'per_frame.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for method,conditions in results.items():
        for condition,row in conditions.items():print(f"{method}/{condition}: xy={row['xy_after_m']:.6f} yaw={row['yaw_after_deg']:.6f} applied={row['applied']}/{row['agent_frames']}")
    print(report['status'],out/'result.json')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
