"""Print a short communication experiment summary; never change input results."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('result_json',type=Path)
    args=parser.parse_args()
    r=json.loads(args.result_json.read_text(encoding='utf-8-sig'))
    a=r.get('arguments',{});n=r.get('network',{});c=r.get('deadline_input_counts',{})
    print('run:',a.get('output_dir',str(args.result_json.parent)))
    print('frames:',r.get('completed_frames'),'epoch:',r.get('epoch'))
    print('rate_Mbps:',r.get('resolved_rate_mbps'),'period_ms:',a.get('frame_period_ms'),
          'deadline_ms:',a.get('deadline_ms'),'extra_one_way_ms:',a.get('additional_delay_ms',0))
    print('AP30/AP50/AP70:',*(f'{r[k]:.8f}' if k in r else 'NA' for k in ('ap30','ap50','ap70')))
    if 'ap70' in r and 'ap70' in r.get('baseline_ap',{}):
        print('AP70_change_vs_reference_pp:',f"{100*(r['ap70']-r['baseline_ap']['ap70']):+.6f}")
    print('feature_inputs used/excluded:',c.get('remote_scale_inputs_used','NA'),c.get('remote_scale_inputs_excluded','NA'),
          '; late_inputs used/excluded:',c.get('late_inputs_used','NA'),c.get('late_inputs_excluded','NA'))
    print('messages delivered/submitted:',n.get('delivered'),n.get('submitted'),'; states:',json.dumps(n.get('states',{})))
    print('completed_UDP_payload_bytes:',r.get('total_udp_payload_bytes'),
          '; dependency_check:',r.get('all_dependencies_delivered_before_send'),
          '; received_feature_max_diff:',r.get('max_requested_feature_difference'))
    print('acceptance:',json.dumps(r.get('acceptance_checks',{})))
    print('prediction_verified/max_diff:',r.get('prediction_verified_frames'),r.get('prediction_max_abs_difference'))
    print('GT_sha256:',r.get('gt_sha256'))
    print('full_result:',args.result_json)


if __name__=='__main__':main()
