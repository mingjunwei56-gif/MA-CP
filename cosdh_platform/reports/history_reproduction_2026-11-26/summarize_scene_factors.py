"""Summarize observational factors, with distance-stratified motion checks."""
import csv,json,hashlib,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent

def summarize(rows):
    movements=[float(r['motion_xy_m']) for r in rows if r['motion_xy_m']]
    return dict(sync_correct_observations=len(rows),lost_correct_observations=sum(r['lost_tp70']=='True' for r in rows),
        lost_fraction=sum(r['lost_tp70']=='True' for r in rows)/len(rows) if rows else None,
        median_motion_m=statistics.median(movements) if movements else None)

def main():
    p=HERE/'scene_factors/per_target.csv'
    rows=list(csv.DictReader(p.open(encoding='utf-8-sig')))
    usable=[r for r in rows if r['warmup']=='False' and r['sync_tp70']=='True']
    per_scene={str(s):summarize([r for r in usable if int(r['scene'])==s]) for s in range(16)}
    stratified=[]
    for lo,hi in [(0,20),(20,40),(40,70),(70,200)]:
        for name,fast in [('motion<0.6m',False),('motion>=0.6m',True)]:
            part=[r for r in usable if lo<=float(r['distance_m'])<hi and r['motion_xy_m']
                  and (float(r['motion_xy_m'])>=.6)==fast]
            stratified.append(dict(distance_interval_m=[lo,hi],motion_group=name,**summarize(part)))
    first=summarize([r for r in usable if int(r['frame'])<10])
    rest=summarize([r for r in usable if int(r['frame'])>=10])
    result=dict(status='SCENE_FACTOR_STRATIFICATION_COMPLETED',first10_nonwarmup=first,rest_nonwarmup=rest,
                per_scene=per_scene,distance_stratified_motion=stratified,
                source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                scope='Observational correct-to-incorrect transitions, not AP or causal effect. 0.6m threshold follows prior diagnostic bin boundary, not physical calibration.')
    (HERE/'scene_factors/stratified_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    text='''全量AP说明后的本地原因排查（2026-11-26）

数据范围与方法
只读读取本地test-012.zip中的原始标注和点云，不修改CoSDH和旧结果。
2170帧的32244个GT观测均通过世界坐标中心与原始标注ID核对，中心匹配门限0.02m。
运动使用同一原始目标ID在相邻采样帧的世界XY位移，不从预测漂移反推运动。
物理采样间隔尚未在此审查中确认，因此数值单位是米/相邻采样帧，不是m/s。
点数抽样规则在统计前固定：每场景均匀4个非预热帧，加开头9个非预热帧，共72帧。
统计当前自车和当前范围内邻车原始点云在GT三维框内的点数，尚未模拟遮挡射线或体素化。
3项测试通过：旋转框计数、ASCII点云数量检查、不允许任意Python对象的标注加载。

一、目前最明确的场景因素是目标运动量
以下“损失率”专指：同步正确达到IoU0.7的观测中，旧1帧不再达到IoU0.7的比例。
它不是AP下降百分比。预热帧被排除，同一物理车辆跨帧重复统计，非独立样本。
相邻位移<0.1m：57/3433，损失1.66%。
相邻位移0.1-0.3m：42/1885，损失2.23%。
相邻位移0.3-0.6m：459/6105，损失7.52%。
相邻位移0.6-1.0m：4357/11645，损失37.42%。
相邻位移>=1.0m：3249/6898，损失47.10%。

二、不是简单由距离一项替代解释
在相同粗距离分组中，运动较大组仍更容易失去原本正确的匹配：
0-20m：位移<0.6m损失1.55%（3556观测），>=0.6m损失13.32%（5720观测）。
20-40m：2.85%（4348） vs 48.39%（5790）。
40-70m：9.22%（2700） vs 56.52%（5241）。
>=70m：15.87%（819） vs 60.27%（1792）。
这比仅观察“全测试集更复杂”更具体，但仍不是完全控制场景/方位/大小后的因果估计。

三、回应前10帧与其余场景的差异
前10帧排除预热后，原本正确观测的运动中位数0.5245m；其余样本0.7299m。
低退化场景2021_08_23_15_19_19，原本正确观测运动中位数0m；AP70从0.980155到0.975841。
高退化场景2021_08_23_17_22_47，运动中位数0.968m；AP70从0.990334到0.186805。
这是原始标注支持的运动相关性，不再只是用预测框残差猜测目标运动。
但不同场景的遮挡、视角、位置等也不同，不能把两场景差值全算成运动贡献。

四、遮挡/自车观测不足的证据到哪一步
72帧抽样中，自车框内0点的同步正确观测60个，旧1帧失去21个（35.00%）。
自车1-4点：37/112（33.04%）；5-19点：55/189（29.10%）；>=20点：117/755（15.50%）。
这些结果支持“自车点数不足时更容易受历史协同信息损伤”的关联。
但0点/少点也可能来自距离、传感器范围、扫描稀疏和几何视角，不能直接命名为已确认遮挡。
点数样本仅72帧；尚未给出运动/距离匹配后的遮挡独立效应，也未使用地图或射线进行遮挡验证。

五、当前判断及边界
现在可以把原因范围缩小为：新增样本包含更多运动较大的目标；运动与旧信息定位损伤强相关；
自车观测不足又可能增加协同依赖。但尚不能声称这两项解释了全部AP损失。
没有改变晚期融合、网络参数、截止时间或CoSDH算法；未用GT校正预测来制造改善结果。
远端严格配对推理继续用于核实运行一致性，本地原始数据审查与之互补，互不替代。

证据文件
scene_factors/result.json：距离、运动、点数分组及样本列表。
scene_factors/per_target.csv：逐帧逐目标关联结果。
scene_factors/raw_member_sha256.json：所有实际读取的ZIP成员哈希。
scene_factors/stratified_summary.json：按距离分组的运动检查和逐场景统计。
saved_audit/per_scene.csv：16场景的AP对照。
'''
    (HERE/'本地场景因素排查结论.txt').write_text(text,encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
