独立场景可靠性数据试采 v1（2026-12-07）

目的
停止在原同一短片段20帧上继续调规则，先建立按场景隔离、可观测特征与离线标签分开的数据管线。
本次只编制清单并小规模采集，不训练、不校准阈值、不做AP，不改原CoSDH。
独立目录anchor_reliability_data_v1；固定原bev_supported作为待判断的候选机制，不把最高点落点方案变成主线。

重要：不能把这些数据称为全系统从未见过的独立测试
官方test此前已用于2170/2090帧原基线与多轮研究，本轮全部不采样，仅核对场景名/时间键清单。
官方validate也曾用于条件编码验证，本轮用作校准来源，不称为未触碰的最终测试。
新可靠性模块的module_holdout取自预先保留的官方train场景；它与本模块拟合场景不重叠，但冻结CoSDH骨干可能训练过这些场景。
因此只验证新模块的场景留出；完整系统的外部独立数据验证尚未具备，不作这种声明。

固定采样设计
单一主种子303；场景按SHA256(seed,官方来源,scene_id)排序，选择与标签无关。
fit：官方train中4个场景；calibration：官方validate中2个场景；module_holdout：官方train另外2个场景。
每场景8个分散时间位置，跳过前5个参考帧，使用选中max_cav=5车辆共同存在的时间键；不插值。
共64基础帧，每帧两个条件，共128次冻结特征读取。邻车样本条数由原70米范围及实际可用邻车决定，不能预先保证固定数量。
目录遍历/第一辆ego/时间键顺序与原评估数据集一致，启动后核对len_record、scene顺序和实际时间键。
场景跨官方划分重叠、文件缺失、场景数不足或索引不一致时直接报错，不自动改设计或换场景补数量。

两个同步条件
clean：不注入位姿误差。
pose_mixture：每帧分别从[0.05,0.5]米和[0.1,1.0]度均匀抽取XY/yaw高斯标准差，再按原PoseErrorDataset机制注入远端独立误差，ego保持准确。
主种子303按官方来源/帧命名空间派生随机流，不做多种子重复或参数网格扫描。
注入尺度和实际误差不会输入可靠性特征；两条件同一基础帧的原始局部数据/选择链路哈希必须一致。
仅age0，不加入需求反馈陈旧、目标运动补偿、随机信道或网络排队；这些因素后续分别扩展。
该误差混合是受控训练样本设计，不是实物设备误差模型或漂移过程。

固定原处理
CoSDH epoch26、原骨干/压缩/融合/检测头冻结；本轮只读取原第0尺度本地BEV特征。
原BEV候选+几何支持筛选保留原坐标和原描述子；最高点仅用于固定的支持判定，不作为新的发送坐标。
128上限、16维INT8、1厘米XY量化，原匹配/RANSAC/工程门限不变。
实际encode/decode接收摘要，实际serialize原应用校正；不传原始远端点云给估计器。
数据只进行评估式特征提取，即使来源为官方train也使用train=False，避免随机ego与训练数据增强改变协议。

可观测输入（observables.jsonl与observations.zip）
空间留出函数以冻结快照observable_spatial_probe.py随包提供；原探针仅在本地运行过，不要求服务器另行安装其目录。快照来源哈希见probe_snapshot.json。
features只包含锚点数、匹配/内点比例、原候选资格、拟合RMSE/改善、空间分布、描述子距离、由估计位姿计算的范围覆盖、候选更新量及空间留出信号。
原真值矩阵、注入尺度、条件名、离线误差和标签不进入features函数。
metadata含role、scene、时间键、路由与group_id，仅作场景分组和对齐，禁止作为预测特征。
clean/mixture同一基础帧共享group_id；所有条件/邻车均随scene分组，不能以后随机按行切训练测试。
训练工具只能读取feature_schema.json白名单内的features；缺失值处理、标准化、特征选择也只能在fit场景拟合。
保留双方实际锚点/描述子、初始矩阵与原互近邻索引，便于以后在本地重新构造特征，避免反复GPU提取。

离线标签（labels.jsonl与evaluation_only.zip）
只有可观测特征和候选动作已生成后，才读取准确变换生成标签。
保留原已应用动作的误差，以及安全工程约束内原SVD候选的误差，即使旧接受门限未接受该候选也记录其潜在结果，避免只给已接受样本标注。
超限/退化/无拟合候选标为candidate_unavailable，不伪造成功或中性标签。
每个候选分别记录XY收益、航向收益，分joint_improvement/joint_harm/mixed/neutral；不随意加权成一个“好坏”分数。
这是几何效用代理，不是检测AP、任务效用或最终语义压缩收益标签。
准确矩阵、注入尺度仅放evaluation_only.zip；不混入observations.zip。

开销与完整性
记录真实摘要和原应用校正的逐邻车单播应用字节；位姿流/配置/session/ACK/无线资源不在本试采口径。
反事实候选的编解码仅用于离线标签，不当作额外空口发送。
两份ZIP集中保存数组/报文，避免每点/每帧生成大量小文件。
原输入、权重/缓冲及上游源码不可变检查；结果文件记录哈希。
保留候选不可用、无邻车、单类别等情况，不自动扩大噪声/重采样来美化数据。
COMPLETED只表示试采完成，training_ready固定为False，先检查样本覆盖和标签分布；不意味着训练或性能验收通过。

本地PowerShell，一行上传，不启动GPU
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\anchor_reliability_data_v1\upload.ps1"

服务器cosdh环境，一行解压并试采
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research && tar -xzf anchor_reliability_data_v1_20261207.tar.gz && python -u anchor_reliability_data_v1/collect_samples.py --task collect

若只查看CPU采样清单，将--task collect改为--task plan；不需要两者都运行。
发送最后3个role的candidate_labels、可能的多样性警告和RELIABILITY_SCENE_DATA_PILOT_COMPLETED即可。
输出新时间戳目录，拒绝覆盖。真实数据/CUDA采集需服务器，本地只做合成目录、标签边界、模块导入及编译检查。
