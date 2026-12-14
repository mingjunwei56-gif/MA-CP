"""Read-only analysis of existing anchor pilot evidence. No model/retraining/gate search."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

PILOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PILOT))
from anchors import decode_summary, encode_correction, decode_correction
from registration import SETTINGS

CONDITIONS = ('clean_age0', 'noisy_age0', 'noisy_age1')
EPS = 1e-9
WEIGHT_SHA = '2561e74ba9cee60f867e3929ce4822eee7af967771ce9dffcb51745ea2af32f2'
CONFIG_SHA = 'ccd0adba7b66129ab7d3b8f6a3eec206ec7e7a0d441691b067a856b101c19afd'
QUALITY = ('matches', 'inliers', 'inlier_fraction', 'rmse_before_m', 'rmse_after_m',
           'rmse_improvement_m', 'spread_eigenvalue_m2', 'proposed_shift_m', 'proposed_yaw_abs_deg')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(test, message):
    if not test:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def stats(values):
    values = [float(v) for v in values if v is not None]
    return dict(n=len(values), min=min(values), median=statistics.median(values), max=max(values)) if values else dict(n=0, min=None, median=None, max=None)


def flatten(row):
    a = row['registration']
    delta = a.get('proposed_delta')
    b, c = row['metric_before'], row['metric_after']
    out = dict(condition=row['condition'], frame=row['frame'], sender_id=row['sender_id'], receiver_id=row['receiver_id'],
        accepted=a['accepted'], reason=a['reason'], matches=a['matches'], inliers=a['inliers'],
        inlier_fraction=a['inliers']/a['matches'] if a['matches'] else None,
        rmse_before_m=a.get('rmse_before_m'), rmse_after_m=a.get('rmse_after_m'),
        spread_eigenvalue_m2=a.get('spread_eigenvalue_m2'),
        proposed_shift_m=math.hypot(*delta[:2]) if delta else None,
        proposed_yaw_abs_deg=abs(math.degrees(delta[2])) if delta else None,
        xy_before_m=b['xy_m'], xy_after_m=c['xy_m'], yaw_before_deg=b['yaw_deg'], yaw_after_deg=c['yaw_deg'],
        xy_change_m=c['xy_m']-b['xy_m'], yaw_change_deg=c['yaw_deg']-b['yaw_deg'])
    out['rmse_improvement_m'] = out['rmse_before_m']-out['rmse_after_m'] if out['rmse_before_m'] is not None else None
    return out


def summarize(rows):
    result = dict(frames=len({r['frame'] for r in rows}), checked_agent_frames=len(rows),
        accepted=sum(r['registration']['accepted'] for r in rows),
        reasons=dict(Counter(r['registration']['reason'] for r in rows)),
        unicast_summary_bytes=sum(r['summary_application_bytes'] for r in rows),
        returned_correction_bytes=sum(r['correction_application_bytes'] for r in rows))
    for metric, name in (('xy_m', 'xy'), ('yaw_deg', 'yaw')):
        unit = 'm' if name == 'xy' else 'deg'
        result[f'mean_{name}_before_{unit}'] = statistics.mean(r['metric_before'][metric] for r in rows)
        result[f'mean_{name}_after_{unit}'] = statistics.mean(r['metric_after'][metric] for r in rows)
        prefix = 'translation' if name == 'xy' else 'yaw'
        result[prefix+'_improved'] = sum(r['metric_after'][metric] < r['metric_before'][metric]-EPS for r in rows)
        result[prefix+'_worsened'] = sum(r['metric_after'][metric] > r['metric_before'][metric]+EPS for r in rows)
    return result


def analyze(source):
    source = Path(source).resolve()
    result, provenance = read(source/'result.json'), read(source/'provenance.json')
    manifest = read(PILOT/'manifest.json')
    for name, expected in manifest.items():
        check(sha(PILOT/name) == expected, 'Local pilot/dependency hash differs: '+name)
    check(provenance['release_sha256'] == manifest, 'Remote pilot release differs from pinned local pilot')
    check(result['status'] == 'ANCHOR_GEOMETRY_SMOKE_COMPLETED', 'Incomplete/unknown source result')
    check(set(result['results']) == set(CONDITIONS), 'Conditions differ')
    check(provenance['registration'] == SETTINGS and provenance['seed'] == 303 and provenance['frames_each'] == 10, 'Source settings differ')
    check(provenance['conditions'] == [['clean_age0',0,0.,0.],['noisy_age0',0,.2,.5],['noisy_age1',1,.2,.5]], 'Controlled cases differ')
    check(provenance['proposal'] == dict(max_anchors=128, descriptor_dim=16, separation_m=2, coordinate_step_m=.01), 'Anchor specification differs')
    check(provenance['training'] is False and provenance['AP_evaluated'] is False, 'Unexpected training/AP scope')
    baseline = {Path(p).name: h for p,h in provenance['baseline'].items()}
    check(baseline == {'config.yaml':CONFIG_SHA,'net_epoch26.pth':WEIGHT_SHA}, 'Baseline hashes differ')
    check(provenance['feature_id'] == 'cosdh26:'+WEIGHT_SHA+':scale0:group16-pool3-centroid-v1', 'Feature identity differs')
    rows = [json.loads(line) for line in (source/'frames.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    check(bool(rows), 'No per-frame evidence')
    fingerprints = {p.name: sha(p) for p in (source/'result.json', source/'provenance.json', source/'frames.jsonl')}
    seen = set()
    packets = {}
    for row in rows:
        condition = row['condition']
        check(condition in CONDITIONS, 'Unknown row condition')
        check(type(row['frame']) is int and row['frame'] >= 5, 'Invalid common frame')
        identity = (condition, row['frame'], row['sender_id'], row['receiver_id'])
        check(identity not in seen, 'Duplicate per-agent frame')
        seen.add(identity)
        a = row['registration']
        check(type(a['accepted']) is bool, 'Non-boolean acceptance')
        check(type(a['matches']) is int and type(a['inliers']) is int and 0 <= a['inliers'] <= a['matches'] <= 128, 'Invalid match/inlier counts')
        check(a['matches'] <= min(row['receiver_anchor_count'],row['sender_anchor_count']), 'More matches than anchors')
        check(row['age'] == (1 if condition == 'noisy_age1' else 0), 'Observation age differs')
        check(row['summary_age_at_encode_ms'] == 0 and row['remote_observation_age_ms'] == row['age']*100, 'Age labels differ')
        for metrics in (row['metric_before'], row['metric_after']):
            check(all(finite(metrics[k]) and metrics[k] >= 0 for k in ('xy_m','yaw_deg')), 'Invalid true-error audit')
        for name in ('rmse_before_m', 'rmse_after_m', 'spread_eigenvalue_m2'):
            check(a.get(name) is None or (finite(a[name]) and a[name] >= 0), 'Invalid fit quality')
        if a.get('proposed_delta') is not None:
            check(len(a['proposed_delta']) == 3 and all(finite(v) for v in a['proposed_delta']), 'Invalid proposal delta')
        check(len(a['delta']) == 3 and all(finite(v) for v in a['delta']), 'Invalid accepted delta')
        if not a['accepted']:
            check(all(v == 0 for v in a['delta']) and all(v == 0 for v in row['decoded_delta']), 'Fallback changed pose')
            check(all(close(row['metric_before'][k],row['metric_after'][k]) for k in ('xy_m','yaw_deg')), 'Fallback errors differ')
        else:
            check(a['reason'] == 'accepted' and a['inliers'] >= 6, 'Accepted state differs')
            check(a['rmse_before_m'] is not None and a['rmse_after_m'] is not None and a['spread_eigenvalue_m2'] is not None and a.get('proposed_delta') is not None, 'Accepted audit incomplete')
            check(a['spread_eigenvalue_m2'] >= SETTINGS['min_spread_eigenvalue_m2'], 'Accepted degenerate fit')
            check(math.hypot(*a['delta'][:2]) <= SETTINGS['max_delta_translation_m'] and abs(math.degrees(a['delta'][2])) <= SETTINGS['max_delta_yaw_deg'], 'Accepted correction exceeds gates')
            check(a['rmse_after_m'] <= SETTINGS['inlier_m'] and a['rmse_before_m']-a['rmse_after_m'] >= SETTINGS['min_rmse_improvement_m'], 'Accepted fit does not pass gates')
        path = source/f"{condition}_frame{row['frame']}_summary.bin"
        blob = path.read_bytes()
        fingerprints[path.name] = hashlib.sha256(blob).hexdigest()
        meta, xy, _ = decode_summary(blob, receiver_id=row['receiver_id'], frame=row['frame'], feature_id=provenance['feature_id'])
        check(meta['time_ms'] == row['frame']*100. and len(xy) == row['receiver_anchor_count'], 'Summary time/count differs')
        check(len(blob) == row['summary_application_bytes'], 'Summary byte count differs')
        response = encode_correction(a['delta'], blob, sender_id=row['sender_id'], receiver_id=row['receiver_id'], frame=row['frame'])
        check(len(response) == row['correction_application_bytes'], 'Correction length cannot be reproduced')
        decoded = decode_correction(response, blob, sender_id=row['sender_id'], receiver_id=row['receiver_id'], frame=row['frame'])
        check(decoded.tolist() == row['decoded_delta'], 'Correction FP32 decode differs')
        packets[(condition,row['frame'],row['receiver_id'])] = hashlib.sha256(blob).hexdigest()
    groups = {condition:[r for r in rows if r['condition'] == condition] for condition in CONDITIONS}
    recomputed = {condition:summarize(part) for condition,part in groups.items()}
    for condition, summary in recomputed.items():
        check(summary['frames'] == 10, 'Pilot does not have10 frames/condition')
        for name, value in summary.items():
            recorded = result['results'][condition][name]
            check(close(value,recorded) if type(value) is float else value == recorded, 'Summary mismatch: '+condition+':'+name)
    flat = [flatten(row) for row in rows]
    groups_quality = dict(
        clean_accepted=[r for r in flat if r['condition'] == 'clean_age0' and r['accepted']],
        noisy_accepted_xy_improved=[r for r in flat if r['condition'] != 'clean_age0' and r['accepted'] and r['xy_change_m'] < -EPS],
        noisy_accepted_xy_worsened=[r for r in flat if r['condition'] != 'clean_age0' and r['accepted'] and r['xy_change_m'] > EPS],
        noisy_accepted_yaw_improved=[r for r in flat if r['condition'] != 'clean_age0' and r['accepted'] and r['yaw_change_deg'] < -EPS],
        noisy_accepted_yaw_worsened=[r for r in flat if r['condition'] != 'clean_age0' and r['accepted'] and r['yaw_change_deg'] > EPS])
    quality = {group:{name:stats(r[name] for r in values) for name in QUALITY} for group,values in groups_quality.items()}
    overlap = {}
    for name in QUALITY:
        a,b = quality['clean_accepted'][name],quality['noisy_accepted_xy_improved'][name]
        overlap[name] = dict(clean_n=a['n'], noisy_xy_improved_n=b['n'],
            marginal_ranges_overlap=(max(a['min'],b['min']) <= min(a['max'],b['max'])) if a['n'] and b['n'] else None)
    paired = []
    by_condition = {c:{(r['frame'],r['sender_id'],r['receiver_id']):r for r in flat if r['condition'] == c} for c in CONDITIONS}
    common = set.intersection(*(set(v) for v in by_condition.values()))
    for key in sorted(common):
        paired.append(dict(frame=key[0],sender_id=key[1],receiver_id=key[2],
            conditions={c:by_condition[c][key] for c in CONDITIONS},
            clean_noisy_age0_summary_bitwise_equal=packets[('clean_age0',key[0],key[2])] == packets[('noisy_age0',key[0],key[2])]))
    check(all(sha(source/name) == expected for name,expected in fingerprints.items()), 'Source evidence changed during analysis')
    report = dict(status='ANCHOR_EXISTING_EVIDENCE_DIAGNOSIS_OK', source=str(source), source_sha256=fingerprints,
        checks=['Pinned original pilot/dependencies and provenance','Recomputed all group aggregate counts/means/bytes',
            'Actual feedback CRC/route/frame/version/length','Reconstructed correction length and FP32 delta',
            'Original acceptance gates and zero-delta fallback consistency'],
        results=recomputed, quality_groups=quality, descriptive_range_overlap=overlap,
        common_paired_agent_frames=len(common), unmatched_agent_frames={c:len(v)-len(common) for c,v in by_condition.items()},
        clean_noisy_age0_equal_summary_pairs=sum(r['clean_noisy_age0_summary_bitwise_equal'] for r in paired),
        candidate_decision_rule_fitted=False, gate_parameters_modified=False, model_executed=False,
        scope='Descriptive audit of10 sampled frames/condition; no learned reliability, generalization claim, AP or parameter search. Error labels use existing offline metrics only. Marginal range overlap is not proof of multivariate inseparability.',
        unavailable_evidence=['Sender-local anchor arrays and exact correspondences were not saved by v1; cannot rerun registration or identify static/dynamic object causes from these files',
            'Clean transform matrices were not saved in frames.jsonl; true-error metrics cannot be independently recomputed from observations',
            'Actual returned correction packets not saved; lengths/deltas reconstructed from recorded inputs, not an independent packet capture'])
    return report,flat,paired


def write_outputs(out, report, flat, paired):
    out.mkdir(parents=True,exist_ok=False)
    for name,value in (('analysis.json',report),('paired_frames.json',paired)):
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (out/'per_agent_frame.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['锚点摘要现有证据逐帧诊断','', '源目录：'+report['source'],
        '已复算组统计，并核对摘要CRC/版本/长度、回传增量及原接受门限。没有改门限、运行模型或拟合新决策规则。','']
    for condition,row in report['results'].items():
        accepted=[r for r in flat if r['condition']==condition and r['accepted']]
        xybad=sum(r['xy_change_m']>EPS for r in accepted)
        yawbad=sum(r['yaw_change_deg']>EPS for r in accepted)
        lines += [condition+f"：接受{row['accepted']}/{row['checked_agent_frames']}，其中XY恶化{xybad}，航向恶化{yawbad}。",
            f"  XY {row['mean_xy_before_m']:.6f} -> {row['mean_xy_after_m']:.6f} m；航向 {row['mean_yaw_before_deg']:.6f} -> {row['mean_yaw_after_deg']:.6f} deg。"]
    lines += ['',f"三组共同邻车帧：{report['common_paired_agent_frames']}；其中clean/noisy同步组摘要逐位相同：{report['clean_noisy_age0_equal_summary_pairs']}。",
        '以下按指标比较“无噪声接受组”与“有噪声接受且XY改善组”。区间仅描述当前样本，不选取新门限：']
    for name,item in report['descriptive_range_overlap'].items():
        a=report['quality_groups']['clean_accepted'][name];b=report['quality_groups']['noisy_accepted_xy_improved'][name]
        lines.append(f"  {name}: clean(n={a['n']})=[{a['min']},{a['max']}]; noisy_XY_improved(n={b['n']})=[{b['min']},{b['max']}]; 区间重叠={item['marginal_ranges_overlap']}")
    lines += ['', '解释边界：区间重叠说明该指标不能在当前样本上单凭一个单调阈值完全区分这两组，不能证明组合指标无效或方法不可改进。',
        '不同组数量较小，且来自同一小段场景；不能把离线分组结果称为可靠性校准或独立测试。',
        '后续动作：先阅读per_agent_frame.csv、paired_frames.json及本报告，再判断需要补充哪些记录；本分析不会自动修改原型或启动AP。', '', '尚不能核实的事项：']
    lines += ['  '+s for s in report['unavailable_evidence']]
    (out/'逐帧诊断结论.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    report,flat,paired=analyze(args.input_dir)
    out=args.output_dir or args.input_dir.parent/(args.input_dir.name+'_diagnosis')
    write_outputs(out,report,flat,paired)
    for condition,row in report['results'].items():
        print(condition,'accepted/checked:',row['accepted'],row['checked_agent_frames'],
            'XY improved/worsened:',row['translation_improved'],row['translation_worsened'],
            'yaw improved/worsened:',row['yaw_improved'],row['yaw_worsened'])
    print('paired_frames:',report['common_paired_agent_frames'],'clean/noisy_sync_summary_equal:',report['clean_noisy_age0_equal_summary_pairs'])
    print(report['status'],out/'analysis.json')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
