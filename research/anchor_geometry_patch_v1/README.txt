锚点本地几何邻域采集 v1（2026-12-07）

本轮目的
上轮固定线性基线只能减少部分误校正，尚不能稳定保护准确定位和改善有误差定位。
不继续围绕既有留出样本调门槛，先补充真正缺失的局部几何观测，为后续跨视角物理对应研究提供数据。
当前196条原记录只有锚点XY/16维语义描述子/匹配与位姿等，不能从中恢复锚点附近的实际几何点。
因此本轮需要服务器再次提取特征，但不训练，不更改CoSDH、配准、摘要、校正动作，也不计算AP。

固定范围
沿用anchor_reliability_data_v1的原64个基础帧、8个场景、角色分组和主种子303，不新增或替换场景。
复跑clean/pose_mixture两工况，共128次冻结特征提取，核对全部196条原邻车帧记录。
几何本应不受这两工况位姿误差影响：每个本地agent-frame只保存一份，第二工况按数组哈希逐位核对。
预计64个ego加98个邻车，共162个本地agent-frame；实际严格按原参考数据验证。
原test不采样。所有这些场景已经探索过，不再称未触碰独立测试。

如何采集
在独立进程运行原采样器，包装其数据集、特征读取和几何支持函数；返回原函数原对象，只增加旁路观察。
模型输入体素在原forward前复制，避免PillarVFE处理后改变原始XYZ含义。
本地有效点=原体素中voxel_num_points指定的真实有效槽，排除零填充和其他agent，不引入未被原预处理保留的点。
保留原全部BEV候选XY和16维语义描述子，并标记原bev_supported子集；不再使用最高点替换锚点坐标。
对每个原候选，记录水平圆形半径3.2米内的有效XYZ，保留全部原高度范围。
3.2米=4个原0.8米BEV单元，只是固定离线记录覆盖范围，不是精确物理尺度、匹配接受门槛或已调优值。
保存点的原体素行号、槽号、候选到邻域点的CSR索引，以便核对来源；重叠邻域共享同一份点数组。
不截取最高点、不强制固定点数、不随机下采样，也不为稀疏/空邻域补造点。
准确位姿、目标GT、速度、未来观测不进入几何采集函数。

必须通过的一致性检查
原计划、observables.jsonl、labels.jsonl、feature_schema和provenance文件字节必须与原参考一致。
原观测ZIP及evaluation_only ZIP逐数组dtype/shape/bits、逐报文bytes核对；ZIP容器时间戳可不同。
原结果所有非容器哈希字段必须一致；原输入文件哈希运行前后保持不变。
clean/noisy本地几何数组必须逐位一致；所有原帧覆盖且不重复。
任何不一致都报错，不输出采集成功标记，不静默换帧或放宽容差。
原准确位姿标签只在原采样器自身的离线评估及最后的复现比较中读取，不进入新几何邻域生成。

输出
geometry_patches.zip：每个本地agent-frame一份压缩数组；含XYZ、BEV候选、原描述子、支持子集、邻域索引和点来源。
geometry_index.jsonl：角色/场景/时间/车辆ID与点数、空邻域数、数组哈希。
reproduced_pilot：完整复现的原128次特征读取及196条原记录，用于一致性证据。
result.json：覆盖、逐位一致性、原样本/源码哈希、邻域记录规模。
集中写少量ZIP/JSONL，避免每个点/每个锚点产生小文件。

边界与下一步
这只是诊断数据，不是新几何描述子、可重复关键点检测器或新校正算法。
保存的是原体素保留点，不是完整原PCD，也不能假定所有点是静态结构或跨视角同名点。
没有把邻车点云提供给现有在线估计器；本轮没有定义新空口消息，不把ZIP大小当作摘要发送量。
后续若从这些点提取局部形状摘要，必须设计实际编码并计入额外反馈成本，再评估其作用。
仅靠内部残差不能区分一致的对应偏差与真实位姿误差；采集更多点并不自动解决该可辨识性问题。
原线性基线和所有负面结果保留，本轮不声称改善定位、检测AP或通信开销。

本地PowerShell一行上传
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\anchor_geometry_patch_v1\upload.ps1"

服务器cosdh环境一行运行
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research && tar -xzf anchor_geometry_patch_v1_20261207.tar.gz && python -u anchor_geometry_patch_v1/capture.py

默认参考原runs/pilot_20261207_061436；默认新建时间戳目录，拒绝覆盖。上传不会启动GPU。
完成后只发最后ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED、逐位检查和full_result三行即可。
中途出现RELIABILITY_SCENE_DATA_PILOT_COMPLETED仅表示原采样流程复现结束；只有最终ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED才表示本轮全部核对通过。
本地无OPV2V/CUDA，不能声称真实模型采集已通过；本地只验证合成几何/观察包装器、发布包和原源码保护。
