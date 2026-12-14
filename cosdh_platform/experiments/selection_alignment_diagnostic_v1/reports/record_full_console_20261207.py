"""Record user-reported full-run evidence without changing experimental code."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / 'joint_spatiotemporal_v1/reports/full_20261206_212103/analysis.json'
prior = json.loads(PRIOR.read_text(encoding='utf-8'))
rows = [
    ('native_reference', .456350, 0., 23.52, 0.),
    ('identity', .456350, 0., 23.52, 0.),
    ('selection_oracle', .456441, .009090, 23.51, 3.11),
    ('alignment_oracle', .596915, 14.056411, 23.52, 0.),
    ('both_oracle', .597196, 14.084550, 23.51, 3.11),
    ('clean_pose_reference', .597196, 14.084550, 23.51, 3.11),
]
assert abs(prior['results']['age1_xy0.2_yaw0.5']['ap70']-.456350) <= .0000005
assert abs(prior['results']['age1_xy0_yaw0']['ap70']-.597196) <= .0000005
record = dict(
    schema='user-reported-selection-alignment-full-v1', recorded_date='2026-12-07',
    evidence_source='User-pasted server console. Full result.json and per-frame evidence have not been downloaded or independently checked locally.',
    remote_run='/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/selection_alignment_diagnostic_v1/runs/evaluate_20261207_102822',
    reported_status='SELECTION_ALIGNMENT_EVALUATE_OK', frames=2090, seed=303,
    age_frames=1, xy_std_m_per_axis=.2, yaw_std_deg=.5,
    precision='AP70 and mask statistics retain console rounding; change_pp copied from console.',
    results=[dict(name=n, ap70=a, change_pp=c, selected_percent=s, mask_flip_percent=m) for n,a,c,s,m in rows],
    server_reported_bitwise_counts=dict(identity=2090, oracle_routing=2090, previous_joint=2090, previous_age=2090),
    prior_local_analysis_sha256=hashlib.sha256(PRIOR.read_bytes()).hexdigest(),
    local_checks=['Rounded native AP70 agrees with downloaded joint baseline', 'Rounded clean-pose AP70 agrees with downloaded age-only baseline'],
    derived=dict(
        both_minus_alignment_pp_from_reported_changes=14.084550-14.056411,
        selection_alignment_interaction_pp_from_reported_changes=14.084550-14.056411-.009090,
        current_clean_ap70=prior['results']['clean']['ap70'],
        ego_ap70=prior['results']['ego']['ap70'],
        age_only_ap70=prior['results']['age1_xy0_yaw0']['ap70'],
        remaining_gap_to_current_clean_pp=100*(prior['results']['clean']['ap70']-prior['results']['age1_xy0_yaw0']['ap70']),
        remaining_gap_below_ego_pp=100*(prior['results']['ego']['ap70']-prior['results']['age1_xy0_yaw0']['ap70'])),
    scope='Fixed age1. Offline accurate historical poses only; alignment jointly includes intermediate feature warp and late-box transforms. Not temporal compensation, not a deployable correction method. Selected/mask counts are not transmitted bytes. No statistical confidence interval or universal claim.',
    next_step='Archive complete run evidence; then develop a causal geometric-summary prototype in isolation, with temporal correction retained as a separate required component. No new training launched.')
(HERE/'full_console_20261207.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
text = '''筛选与对齐诊断：完整集结论（2026-12-07）

证据：用户粘贴的服务器控制台。完整result.json与逐帧审计尚未下载；不宣称已在本地独立验收远端全部证据。
运行：evaluate_20261207_102822；2090帧；seed303；邻车age1；平移噪声每轴std0.2m；航向std0.5度。

模式                     AP70       相对原受损基线变化(pp)   选择比例     掩码翻转
native_reference         0.456350     0.000000                23.52%       0.00%
identity                 0.456350     0.000000                23.52%       0.00%
selection_oracle         0.456441    +0.009090                23.51%       3.11%
alignment_oracle         0.596915   +14.056411                23.52%       0.00%
both_oracle              0.597196   +14.084550                23.51%       3.11%
clean_pose_reference     0.597196   +14.084550                23.51%       3.11%

1. 本组工况下，主要可恢复损伤位于特征与晚期框几何对齐路径。
仅纠正筛选所用的置信度和有效区域warp，虽然3.11%的掩码位置发生改变，AP70只增加0.009090个百分点。纠正特征warp及晚期框变换则增加14.056411个百分点。
这不表示供需筛选本身没有价值，也不表示任何误差条件下摘要都没有作用。该因子只测试筛选几何，没有测试新学习摘要的全部作用。

2. 两条几何路径全纠正后，恢复到age1单独受损的原基线。
both_oracle相对alignment_oracle仅增加0.028139个百分点；AP70的阶段效应不能当作独立贡献率相加。alignment因子同时包含中间特征和晚期框，尚未拆分二者贡献。

3. 空间校正仍不足以让协同超过自车。
同帧原无损AP70=0.919592；自车=0.762125；几何全纠正且仍age1=0.597196。
后者低于自车16.492913个百分点，距当前同步无损32.239636个百分点。此剩余差距属于本历史观测协议的损伤，含动态场景变化及原有混合时刻链路选择等，不能全部归结为目标运动或网络时延。
因此，本研究同时需要几何校正与时间一致性处理；“只对齐需求摘要、而不处理实际特征与晚期框的时空关系”不足以解决已观测问题。

4. 一致性与证据边界。
服务器报告identity、oracle路由、旧联合基线及旧age基线四类逐位一致性均为2090帧。本地与已下载旧基线核对后，控制台四舍五入AP70一致。oracle使用准确历史位姿，不能称为部署算法或未来信息补偿；选择比例不是实际通信节省。

5. 方法取舍与下一步。
保留原结果，不再追加类似筛选几何扫描。先归档本次完整证据；后续在独立研究目录实现可实际发送的几何锚点摘要及不读取误差真值的匹配/配准，确认其能纠正实际特征/晚期框路径并计入反馈成本。时间补偿保持为独立必要环节，不以几何oracle结果宣称已解决。本次仅记录结果，没有启动新训练。
'''
(HERE/'筛选与对齐诊断完整集结论_20261207.txt').write_text(text, encoding='utf-8')
print('FULL_CONSOLE_RECORDED_PRIOR_AP_MATCHED')
