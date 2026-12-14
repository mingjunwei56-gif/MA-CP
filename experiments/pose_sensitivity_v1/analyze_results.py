"""Recompute downloaded pose sensitivity metrics; no inference or source edits."""
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'downloaded/full_20261128_003539'
OUT=HERE/'reports/full_20261128_003539'


def main():
    suite=json.loads((SOURCE/'suite_result.json').read_text())
    partial=json.loads((SOURCE/'partial_results.json').read_text())
    plan=json.loads((SOURCE/'plan.json').read_text())
    factors=json.loads((SOURCE/'factor_summary.json').read_text())
    assert suite['status']=='POSE_ONLY_FULL_OK'
    assert len(suite['cases'])==len(partial)==len(plan['cases'])==33
    assert set(partial)=={c[0] for c in plan['cases']}==set(suite['cases'])
    assert suite['zero_predictions_verified_frames']==2170
    assert suite['gt_sha256']=='04d37f099277a0d8f49a89840a08ccf4b010cab4a8cd60eb656060a5cb3bf750'
    clean=partial['clean']['ap70'];ego=partial['ego']['ap70']
    for name,mode,xy,yaw,seed in plan['cases']:
        r=partial[name]
        assert r['completed_frames']==2170 and r['epoch']==26 and r['gt_sha256']==suite['gt_sha256']
        for metric in ('ap30','ap50','ap70'):
            if metric in suite['cases'][name]:assert r[metric]==suite['cases'][name][metric]
        if xy is not None:
            assert (xy==0 or yaw==0) and r['position_std_m']==xy and r['yaw_std_deg']==yaw and r['pose_seed']==seed
        assert r['late_fusion_enabled']==(mode=='collaborative')
    assert all(partial['clean'][k]==partial['zero'][k] for k in ('ap30','ap50','ap70'))
    calculated=[]
    for f in factors:
        axis=f['factor'];s=f['sigma']
        vals=[partial[f'{axis}_{s:g}_s{seed}'] for seed in (303,304,305)]
        ap70=[v['ap70'] for v in vals];m=mean(ap70);sd=stdev(ap70)
        assert abs(m-f['mean'])<1e-12 and abs(sd-f['sample_std'])<1e-12
        calculated.append(dict(factor=axis,sigma=s,ap50_mean=mean(v['ap50'] for v in vals),
            ap70_mean=m,ap70_std=sd,change_pp=(m-clean)*100,gain_retention=(m-ego)/(clean-ego),
            seed_min=min(ap70),seed_max=max(ap70),all_seeds_below_ego=all(v<ego for v in ap70)))
    OUT.mkdir(parents=True,exist_ok=True)
    audit=dict(status='DOWNLOADED_RESULTS_RECOMPUTED_OK',cases=33,frames_per_case=2170,
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.glob('*.json')},
        clean_ap70=clean,ego_ap70=ego,groups=calculated,
        verification_scope='Downloaded summaries cross-checked; zero prediction verification reported by server suite. Local prediction ZIPs and full pose audit files not downloaded.')
    (OUT/'analysis.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    lines=['CoSDH原始复现基线：位姿单因素承受能力结果',
        '整理日期：2026-11-29；服务器run：full_20261128_003539',
        '33组×2170帧；10个扰动条件各3种子303/304/305；固定epoch26。',
        '无损协同AP50=%.8f，AP70=%.8f；自车AP50=%.8f，AP70=%.8f。'%(partial['clean']['ap50'],clean,partial['ego']['ap50'],ego),
        'GT哈希一致；服务器报告零误差2170帧预测一致；本地重算汇总通过。',
        '不启用增量、损失、时延、调度或补偿。误差只作用远端位姿估计，中期和晚期同时使用。',
        '', '因素 | sigma | AP50均值 | AP70均值±种子样本标准差 | AP70变化百分点 | 收益保留率']
    for r in calculated:
        label='平移(m/轴)' if r['factor']=='xy' else '航向(度)'
        lines.append(f"{label} | {r['sigma']:g} | {r['ap50_mean']:.6f} | {r['ap70_mean']:.6f} ± {r['ap70_std']:.6f} | {r['change_pp']:+.4f} | {r['gain_retention']*100:.2f}%")
    lines+=['','结论：',
        '1. 平移sigma=0.1m/轴时保留约92.12%的AP70协同收益；0.2m/轴时只保留39.06%；0.5m/轴三个种子均低于自车参考。',
        '2. 航向sigma=0.2度时保留约88.66%的AP70协同收益；0.5度时保留36.55%；1度三个种子均低于自车参考。',
        '3. 以AP70低于自车为收益消失标准，当前采样网格夹住的平移跨越区间为0.2至0.5m/轴，航向为0.5至1度。不能线性插值宣称精确阈值，也不能证明区间内严格单调。',
        '4. 所有已测试等级的三种子均值随误差增大而下降；种子波动小于主要等级间落差。三个种子不是部署可靠性或安全置信证明。',
        '5. 10帧航向0.2度曾提升AP，但全测试集三个种子均下降；小样本结论不成立为整体趋势。',
        '6. AP50也呈下降；0.2m平移时AP50仍约0.9575，但AP70已约0.8226，体现严格IoU指标更早受损。',
        '7. 这里的失效仅指不优于相同GT下自车参考，不等于安全失效，也不等于完全不能检测。',
        '', '限制：平移为世界坐标x/y独立高斯每轴标准差，不是固定二维误差幅度；噪声逐帧独立、ego精确、原链路固定。',
        '仅适用于当前模型权重、OPV2V测试集、误差模型及原中期+晚期路径，不推广为设备定位精度要求。',
        '本地读取四份JSON，未下载逐帧预测ZIP/完整pose_audit；逐位一致依据服务器通过报告。',
        '本轮仅分析记录，不自动扩大扫描、改变算法或引入补偿。']
    (OUT/'位姿单因素实验结论.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('POSE_ANALYSIS_OK',OUT)
    for r in calculated:print(r['factor'],r['sigma'],'AP50',round(r['ap50_mean'],6),'AP70',round(r['ap70_mean'],6),'std',round(r['ap70_std'],6))


if __name__=='__main__':main()
