原始 CoSDH 六自由度位姿误差补充基线 v1（2026-12-08）

1. 本次做什么
此前只扰动世界坐标 x/y 和 yaw。现在补充 z（高程）、roll（横滚）、pitch（俯仰），
以及代表性的三维平移、三维旋转、完整六自由度和 age=1 联合条件。
独立目录，不修改 CoSDH-main、此前实验、PC5 分支、锚点研究或已保存结果。
这是实验实现；服务器 suite_result.json 通过后才表示实际 AP 基线完成。

2. 定义与设置
固定原始模型 epoch26、原供需匹配/压缩/融合/检测头/晚期融合，完全不训练、不补偿。
位姿数组顺序严格沿用原代码：[x,y,z,roll,yaw,pitch]，不是常见的 roll,pitch,yaw 顺序。
平移单位 m；角度单位度。每个启用轴独立零均值高斯误差，参数是各轴标准差。
例如 xyz=0.2m 代表三个轴各自标准差 0.2m，不代表三维误差模长固定 0.2m。
加在邻车该次观测的世界位姿参数上；ego 位姿保持精确。
误差按帧、邻车独立，不表示时序漂移、设备精度分布或机体系误差。
真值、点云/体素、干净位姿和同龄组的邻车选择完全不变。
每组只用 seed303。x/y/yaw 随机流兼容旧实验；z/roll/pitch 使用独立随机流。
从扰动后的全部位姿重建成对 4x4 变换，保证逆变换和环路一致。

3. 28 个正式条件（每组 2090 个共同帧）
01 clean：原模型干净协同。
02 ego：同一 GT 和 ego 压缩/检测路径，仅自车，无远端框。
03 zero6：六轴全部零，必须与 clean 输出数组逐帧相同。
04 legacy_planar：旧适配器，x/y 各 0.2m，yaw 0.5度。
05 planar_compat：新适配器，同上，必须与 legacy_planar 输出数组逐帧相同。
06-10 z_only：标准差 0.1/0.2/0.5/1/2m。
11-15 roll_only：标准差 0.1/0.2/0.5/1/2度。
16-20 pitch_only：标准差 0.1/0.2/0.5/1/2度。
21 x_only：0.2m。
22 y_only：0.2m。
23 xyz：x/y/z 各 0.2m。
24 rpy：roll/yaw/pitch 各 0.5度。
25 sixdof_mixed：x/y/z 各 0.2m，三个角各 0.5度。
26 age1_clean_pose：远端旧一条保存观测，位姿估计无额外噪声。
27 age1_planar：旧一条观测 + 原 x/y/yaw 噪声。
28 age1_sixdof：旧一条观测 + 完整六轴噪声。
所有组均排除每场景前5条观测，与此前联合时空基线保持相同2090帧。
age=1 仍沿用旧实验：历史点云、位姿、远端晚期框一起取历史观测，ego/GT为当前帧。
只记离散保存帧差，不在本实验把它直接换算成连续网络毫秒时延。
保留原混合时刻的范围选择；不同 age 的可用邻车可变化，同 age 的位姿噪声不能改变链接。
已有 x/y 联合和 yaw 扫描继续保留；本次重点补缺失维度，不重做全六因素笛卡尔积。
冒烟为上述11个代表组，每组10帧。程序先冒烟通过，随后自动运行28组正式实验。

4. 必须保留的原模型限制
完整误差先作用于4x4位姿变换；原中期BEV融合从中取二维仿射块，晚期框用完整4x4。
不能为显示六轴影响而改成新的3D融合网络。
平坦坐标姿态下，纯世界 z 扰动可能不改变BEV仿射块；坐标系本身倾斜时可能投影到x/y。
记录 full_pairwise_max_abs、native_bev_affine_max_abs、late_transform_max_abs 及变化帧数。
BEV仿射审计使用原 normalize_pairwise_tfm、scatter网格及voxel_size，与原模型H0/W0路径对应。
原 AP30/50/70 使用 BEV 多边形 IoU，不是体积3D IoU。
原晚期后处理还会做异常高度和三维范围过滤，因此纯 z 噪声仍可能间接影响最终AP。
AP变化很小不能据此声称高度估计正确；本次不替换原评估指标。

5. 验收与结果解释
本地：原函数的CARLA旋转约定、每轴隔离、全零/平面兼容、输入/GT/链接保持、
历史顺序、SE(3)逆/环路、原BEV投影限制、结果校验拒绝错误。
服务器：全零/平面兼容预测数组逐帧比对；所有条件GT/帧集摘要相同；
同 age 输入/链接摘要相同；模型权重和buffer及原源码运行前后不变；
对应旧 joint 全量结果比较 AP、GT/帧摘要、seed/epoch（AP容差1e-7）。
旧结果缺失明确标 NOT_AVAILABLE，不声称已复现；不匹配标FAILED并保留证据。
每组保存 result.json、frames.jsonl、predictions.zip、AP文件和日志；每次新建目录。
不生成成千上万个单帧文件，不自动清理已有实验。服务器先检查可用inode。
suite_result.json 汇总 AP 变化、相对ego增益、协同收益保留比例和误差路径变化。
AP低于ego表示本帧集上的协同收益消失，不直接等于实际驾驶安全失效。
单种子点估计，不承诺单调性/统计显著性；代表组不能声称完成六因素全析因分析。

6. 执行（每条命令单独占一行，无多行粘贴）
Windows 上传，只上传、不启动 GPU：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\experiments\pose_sixdof_v1\upload.ps1"

服务器已激活 cosdh 环境后，解包并后台启动冒烟→全量：
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf pose_sixdof_v1_20261208.tar.gz && python pose_sixdof_v1/launch_full.py

服务器查看进度：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/pose_sixdof_v1/status.py

只做冒烟（前台，选择此方式时不要同时启动上面的自动全量）：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/pose_sixdof_v1/run.py --stage smoke

本地复核与查看计划：
python "E:\MA-SemCom\cosdh\cosdh_platform\experiments\pose_sixdof_v1\test_sixdof.py"
python "E:\MA-SemCom\cosdh\cosdh_platform\experiments\pose_sixdof_v1\run.py" --stage all --plan-only

7. 依据
这是受控敏感性实验，等级是人为扫描变量，不来自无线标准或设备定位规格。
位姿顺序/角度符号：CoSDH-main/opencood/utils/transformation_utils.py 的 x_to_world。
BEV降维：同文件 normalize_pairwise_tfm 和 models/point_pillar_comm_multiscale.py。
框变换/高度过滤：data_utils/post_processor/voxel_postprocessor.py。
BEV AP：utils/eval_utils.py、utils/common_utils.py 的 convert_format。
历史与旧位姿适配器：experiments/age_sensitivity_v1、pose_sensitivity_v1、joint_spatiotemporal_v1。
发布manifest只校验这些原有依赖，不会把它们包含在上传包中覆盖服务器文件。
