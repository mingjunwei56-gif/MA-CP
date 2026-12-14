CoSDH筛选几何与融合几何诊断 v1（2026-12-07）

目的
固定已完成的联合工况：邻车历史1帧、平移高斯每轴std0.2米、航向std0.5度、seed303。
检查其中的位姿误差通过供需筛选几何和非筛选几何路径产生什么影响。
保持原CoSDH权重、压缩、供需规则、最大值融合及检测头；不训练。
本目录独立新增；joint_spatiotemporal_v1及原上游源码不改写。

实际源代码顺序
point_pillar_comm_multiscale.py提取原特征、原点密度需求及原置信度图。
原NaiveCompressor编码、FP16往返、解码，先于Where2comm筛选。
Where2comm依次warp有效区域、warp置信度、warp压缩后的特征；Communication生成掩码。
之后乘掩码并使用原MaxFusion。晚期框另用transformation_matrix变换。
因此这里只诊断原接收网格上的筛选几何，不统计或宣称真实发送载荷节省。

6种运行，全部仍使用相同age1点云、当前ego与当前GT
native_reference：原forward，只有不改张量的记录钩子。
identity：使用诊断路由，但三次warp均传回原带误差矩阵；必须逐位等于native。
selection_oracle：只让有效区域和置信度warp使用准确历史位姿；特征和late框仍带误差。
alignment_oracle：筛选仍带误差；只让特征warp与late框变换使用准确历史位姿。
both_oracle：以上两处都用准确历史位姿。
clean_pose_reference：不替换forward，把原数据中的pairwise/late变换换成准确历史矩阵，直接运行原模型。

两个“几何因子”的明确范围
筛选因子包含置信度与有效区域的坐标映射，不是最优需求/供给真值掩码。
对齐因子同时包含中期特征warp和晚期检测框变换，不单独分解这两者。
准确历史位姿来自AgeDataset返回后、原PoseErrorDataset加噪前的矩阵快照。
只导出变换矩阵与agent顺序，干预不读取目标GT/GT ID/真实速度或未来观测。
准确历史位姿是离线oracle，不是已实现的定位算法或可部署补偿方法。
既有历史1帧的信息年龄保持不变；不补偿目标运动，也不单独建模需求反馈额外陈旧。
原混合时刻距离筛选和历史agent可用性固定为本工况；位姿干预不改变链路。

干预如何实现
不重新实现Where2comm、Communication或MaxFusion。
只在一次原forward内路由其3次warp函数调用，分别选择原矩阵或准确历史矩阵。
验证单batch、3尺度、每尺度严格3次调用及输入角色；异常时也恢复原函数和方法。
该记录/干预器只支持串行、单batch推理；禁止重入。

逐帧验收
1. 原始native预测必须与已完成联合工况predictions.zip逐位一致。
2. identity的预测和掩码必须与native逐位一致。
3. 所有组在warp前的压缩特征必须相同；原batch不能被修改。
4. 仅对齐干预时掩码必须等于native；筛选oracle和both的掩码必须相同。
5. both的预测和掩码必须与clean_pose_reference逐位一致。
6. clean_pose_reference预测必须与联合基线中的age1_xy0_yaw0/predictions.zip逐位一致。
7. 每帧输入/链路审计与原联合工况逐帧记录一致。
完整评估还核对2090帧、GT/输入哈希和既有两端点AP，容差1e-7。
验收不满足即报错并保留已有输出，不悄悄放宽阈值。

输出与解释
result.json记录AP、相对联合基线和ego的变化、筛选比例、掩码翻转/Jaccard、描述性交互差分。
frames.jsonl记录每帧原输入审计、各尺度掩码统计、warp路由、TP/FP。
每组predictions.zip保留预测与GT；原始参考文件不修改。
筛选比例不是真实wire bytes；没有新增通信编码或空口成本结论。
允许单项oracle降低AP，或两项改善不相加，照实记录。
供需掩码和特征在同一接收网格作用；更换其中一处几何可能产生不一致。
这些是反事实诊断，不能把AP变化直接解释成独立贡献百分比或全部损失分解。
剩余时间损伤、原压缩损失、特征/晚期框各自贡献均未在本轮单独识别。

本地PowerShell，一行上传
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\experiments\selection_alignment_diagnostic_v1\upload.ps1"

服务器cosdh环境，一行解压并10帧检查
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf selection_alignment_diagnostic_v1_20261207.tar.gz && python -u selection_alignment_diagnostic_v1/run_diagnostic.py --task smoke

smoke通过后，后台运行完整2090帧
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/selection_alignment_diagnostic_v1/launch_full.py

发送最后6组指标、4类bitwise计数和最终状态即可；完整证据保存在runs目录内。
本地CPU测试使用原函数/类定义及合成模型/AP替身；本地没有真实数据/CUDA，不声称已测真实检测AP。
