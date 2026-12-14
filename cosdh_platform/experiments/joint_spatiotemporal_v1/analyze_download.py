"""Recompute the downloaded joint baseline; no model execution or source edits."""
import argparse
import math
from pathlib import Path
import re

from analysis import validate_results, summarize
from release import HERE, CONFIG_SHA, WEIGHT_SHA, read, save, sha, verify


def require_equal(actual, expected, path='root'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise AssertionError('Fields differ: '+path)
        for key, value in expected.items():
            require_equal(actual[key], value, path+'.'+key)
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isfinite(actual) or abs(actual-expected) > 1e-12:
            raise AssertionError('Float differs: '+path)
    elif actual != expected:
        raise AssertionError('Value differs: '+path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE/'downloaded/full_20261206_212103')
    args = parser.parse_args()
    source = args.source.resolve()
    if not re.fullmatch(r'full_\d{8}_\d{6}', source.name):
        raise ValueError('Expected a full run directory name')
    manifest = verify()
    suite = read(source/'suite_result.json')
    plan = read(source/'plan.json')
    partial = read(source/'partial_results.json')
    log = (source/(source.name+'.log')).read_text(encoding='utf-8')
    conclusions = (source/'conclusions.txt').read_text(encoding='utf-8')
    if suite['status'] != 'JOINT_SPATIOTEMPORAL_FULL_OK' or plan['stage'] != 'full':
        raise AssertionError('Completed full suite required')
    require_equal(plan['settings'], read(HERE/'settings.json'), 'settings')
    require_equal(plan['release_sha256'], manifest, 'release')
    weights = {Path(path).name: value for path, value in plan['baseline'].items()}
    require_equal(weights, {'config.yaml': CONFIG_SHA, 'net_epoch26.pth': WEIGHT_SHA}, 'baseline_hashes')
    expected_plan = [dict(name='clean', mode='collaborative', inject=False, age=0, xy=0., yaw=0.),
                     dict(name='ego', mode='ego', inject=False, age=0, xy=0., yaw=0.)]
    for age in (0, 1):
        for xy in (0., .2):
            for yaw in (0., .5):
                name = 'zero' if age == xy == yaw == 0 else f'age{age}_xy{xy:g}_yaw{yaw:g}'
                expected_plan.append(dict(name=name, mode='collaborative', inject=True, age=age, xy=xy, yaw=yaw))
    require_equal(plan['cases'], expected_plan, 'case_plan')
    invariants = validate_results(partial, plan['cases'], 2090)
    recalculated, contrasts = summarize(partial, plan['cases'])
    require_equal(suite['cases'], recalculated, 'cases')
    require_equal(suite['factorial_contrasts'], contrasts, 'factorial_contrasts')
    require_equal(suite['invariants'], invariants, 'invariants')
    for name, row in partial.items():
        if row['epoch'] != 26 or row['seed'] != 303 or row['common_history_margin'] != 5:
            raise AssertionError('Model/seed/frame margin differs: '+name)
        if row['late_fusion_enabled'] != (row['condition']['mode'] == 'collaborative'):
            raise AssertionError('Late fusion mode differs: '+name)
        line = f"PASS {name}: frames=2090 AP50={row['ap50']:.6f} AP70={row['ap70']:.6f}"
        if log.splitlines().count(line) != 1:
            raise AssertionError('Main log does not match result: '+name)
        if name+': AP70='+f"{row['ap70']:.6f}" not in conclusions:
            raise AssertionError('Server conclusion text differs: '+name)
    if sum(line.startswith('PASS ') for line in log.splitlines()) != 10:
        raise AssertionError('Expected10 PASS lines')
    for key in ('ap30', 'ap50', 'ap70', 'fixed_inputs_sha256', 'clean_links_sha256'):
        require_equal(partial['clean'][key], partial['zero'][key], 'clean_zero:'+key)
    if suite['completed_cases'] != 10 or suite['completed_frames_per_case'] != 2090 or suite['seed'] != 303 or suite['epoch'] != 26:
        raise AssertionError('Unexpected suite counts/model')
    if suite['zero_predictions_verified_frames'] != 2090 or suite['zero_prediction_arrays_bitwise_equal'] is not True:
        raise AssertionError('Missing server zero verification')
    if suite['prior_age_reference']['status'] != 'MATCHED' or suite['prior_age_reference']['errors']:
        raise AssertionError('Existing age reference did not match')
    for key in ('gt_sha256', 'frame_indices_sha256'):
        require_equal(suite[key], partial['clean'][key], key)
    clean, ego = partial['clean']['ap70'], partial['ego']['ap70']
    joint = partial['age1_xy0.2_yaw0.5']['ap70']
    age_only = partial['age1_xy0_yaw0']['ap70']
    spatial_only = partial['age0_xy0.2_yaw0.5']['ap70']
    xy_only = partial['age0_xy0.2_yaw0']['ap70']
    yaw_only = partial['age0_xy0_yaw0.5']['ap70']
    single_loss_sum_pp = 100*((clean-age_only)+(clean-xy_only)+(clean-yaw_only))
    joint_loss_pp = 100*(clean-joint)
    counterfactuals = dict(
        remove_pose_errors_keep_age=dict(ap70=age_only, improvement_vs_joint_pp=100*(age_only-joint),
            change_vs_ego_pp=100*(age_only-ego)),
        replace_history_with_synchronous_observations_keep_pose_errors=dict(ap70=spatial_only,
            improvement_vs_joint_pp=100*(spatial_only-joint), change_vs_ego_pp=100*(spatial_only-ego)),
        remove_both=dict(ap70=clean, improvement_vs_joint_pp=100*(clean-joint)),
        scope='Existing factorial conditions, not results of a practical compensation algorithm. Switching observation age can also change original mixed-time range selection. No inference GT access is proposed.')
    source_hashes = {p.name: sha(p) for p in source.iterdir() if p.is_file()}
    output = HERE/'reports'/source.name
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status='DOWNLOADED_JOINT_BASELINE_RECOMPUTED_OK', recorded_date='2026-12-07',
        source=str(source), source_sha256=source_hashes, analyzer_sha256=sha(Path(__file__)),
        matched_release_sha256=manifest, cases=10, frames_per_case=2090, seed=303, epoch=26,
        gt_sha256=suite['gt_sha256'], frame_indices_sha256=suite['frame_indices_sha256'],
        local_checks=['plan/settings/release hashes', 'baseline recorded hashes', 'all10 frame and GT digests',
            'same-age fixed-input and clean-link digests', 'AP and gain calculations', 'factorial contrasts',
            'main log10 PASS lines', 'clean/zero summary equality', 'server conclusion text'],
        server_only_checks=['2090-frame prediction ZIP bitwise identity', 'old age individual result reproduction',
            'per-frame invariant audit and original source/checkpoint immutability'],
        raw_predictions_downloaded=False, raw_frame_audits_downloaded=False,
        invariants=invariants, results=recalculated, factorial_contrasts=contrasts,
        sum_of_single_factor_losses_pp=single_loss_sum_pp, actual_joint_loss_pp=joint_loss_pp,
        actual_AP_above_naive_additive_prediction_pp=single_loss_sum_pp-joint_loss_pp,
        counterfactuals=counterfactuals,
        next_step='Fixed failing joint condition: diagnose original CoSDH selection versus alignment/fusion before proposing a compensation-aware summary codec. No new experiment launched by this analysis.')
    save(output/'analysis.json', report)
    labels = {'clean': '无损协同', 'ego': '自车参考', 'zero': '零误差验收',
        'age0_xy0_yaw0.5': '仅航向0.5度', 'age0_xy0.2_yaw0': '仅平移0.2米/轴',
        'age0_xy0.2_yaw0.5': '平移+航向', 'age1_xy0_yaw0': '仅年龄1帧',
        'age1_xy0_yaw0.5': '年龄1帧+航向', 'age1_xy0.2_yaw0': '年龄1帧+平移',
        'age1_xy0.2_yaw0.5': '年龄1帧+平移+航向'}
    lines = ['原始CoSDH联合时空误差基线：完整结论', '整理日期：2026-12-07；run：'+source.name,
        '本地下载5个汇总/日志文件，10组×2090帧，epoch26，单seed303。',
        '本地重算汇总通过；无推理、训练、参数调整或新实验。', '',
        '条件 | AP50 | AP70 | 相对无损协同/百分点 | 相对自车/百分点']
    for name, row in recalculated.items():
        lines.append(f"{labels[name]} | {row['ap50']:.6f} | {row['ap70']:.6f} | {row['change_vs_clean_pp']:+.4f} | {row['change_vs_ego_pp']:+.4f}")
    lines += ['', '结论：',
        '1. 仅平移和仅航向仍高于自车；平移+航向降至0.719856，低于自车0.762125。',
        '2. 仅1帧年龄已降至0.597196，低于自车；与10帧smoke中仅年龄仍高于自车的观察不同，正式结论以完整集为准。',
        '3. 所有4个年龄1帧条件均低于自车；三因素组合0.456350，是本轮所测条件中的最低AP70。',
        f'4. 三因素组合相对clean下降{joint_loss_pp:.6f}个百分点，相对ego变化{100*(joint-ego):+.6f}个百分点。',
        '5. 在本轮等级上，增加任一损伤因素的8格相邻比较均表现为AP70下降；不能推广为所有等级必然单调。',
        '', '组合效应：',
        f'三个单因素下降量之和={single_loss_sum_pp:.6f}个百分点；实际三因素下降={joint_loss_pp:.6f}个百分点。',
        f'实际AP比朴素线性叠加预测高{single_loss_sum_pp-joint_loss_pp:.6f}个百分点。',
        '因此不能写成“联合损伤超加性恶化”或“已证明强统计交互”；联合比单因素更差与损伤超过简单相加是两回事。',
        '聚合AP非线性，差分仅作描述；单seed没有给出统计交互或置信区间。',
        '', '已有对照对后续方法的启示：',
        f'从三因素工况仅去掉位姿误差，AP70={age_only:.6f}，改善{100*(age_only-joint):.6f}个百分点，仍低于ego。',
        f'仅换成同步观测而保留双位姿误差，AP70={spatial_only:.6f}，改善{100*(spatial_only-joint):.6f}个百分点，仍低于ego。',
        '这些是已有实验条件对比，不是任何实际补偿算法的成绩；同步观测也可能改变原混合时刻距离筛选。',
        '结果支持同时关注时间与空间一致性，但未证明必须采用某种联合结构，更未证明摘要编码方案优于串联补偿。',
        '', '已核对与限制：',
        '计划/本地release哈希一致；GT/帧集合、同年龄输入/clean链路汇总哈希一致；AP/收益保留率/组合差分与日志一致。',
        '服务器报告zero2090帧预测逐位一致、旧年龄参考MATCHED；本地未下载预测ZIP/逐帧审计/旧年龄逐组文件，不能声称独立重验这些原始证据。',
        '当前GT和ego精确；远端观测与位姿历史化，再扰动远端估计；特征/供给与late框共享同一历史时刻。',
        '保留原算法混合时刻距离筛选，年龄变化会改变clean链路指纹；不是跨年龄固定链路的纯运动错位实验。',
        '当前ego需求按原算法生成，未单独模拟需求反馈额外变旧；不含网络丢包、排队、带宽约束或实测设备信道。',
        '负协同以AP70低于ego定义，不等于安全失效；控制参数不等于设备规格。',
        '', '下一步建议（本次未执行）：',
        '固定本轮联合失败工况，诊断供需选择错误与对齐/融合错误各自的影响；先确定摘要需要解决的具体失效机制。',
        '不继续扩大误差扫描，不直接以此替代对现有补偿基线的公平比较。']
    (output/'联合时空误差基线完整结论.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(report['status'], output)
    for name, row in recalculated.items():
        print(f"{name}: AP70={row['ap70']:.6f} vs_ego_pp={row['change_vs_ego_pp']:+.4f}")
    print('sum_single_loss_pp:', single_loss_sum_pp, 'actual_joint_loss_pp:', joint_loss_pp)
    print('Prediction ZIP identity and prior-age match: server-reported; downloaded summaries recomputed locally.')


if __name__ == '__main__':
    main()
