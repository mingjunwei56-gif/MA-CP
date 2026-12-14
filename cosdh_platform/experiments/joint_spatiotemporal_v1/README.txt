原始CoSDH联合时空误差基线 v1（2026-12-06）

目的
补齐原始CoSDH在时间与空间误差共同存在时的受控损伤基线。
固定原epoch26权重和原供需匹配、压缩、中期融合、晚期融合与检测路径。
不训练，不启用新条件编码器、摘要选择网络、增量通信或补偿。
受控分支和PC5分支原文件均不覆盖。本目录独立新增。

实验设计：完整2×2×2组合
信息年龄：0、1个已保存的采样帧。
平移误差：世界坐标x/y每轴独立高斯标准差0、0.2米。
航向误差：独立高斯标准差0、0.5度。
8个协同组合，加clean原始协同和ego自车参考，共10组。zero与clean做逐位一致性验收。
每组一个seed303。复用旧PoseErrorDataset的SeedSequence([303,当前帧索引,2])及agent排序。
相同当前帧/agent集合下，年龄或误差幅度改变不额外消耗数据预处理随机数。
这些数值是已有单因素结果引导的受控组合，不能解释为某种设备规格或标准要求。
0.2米平移和0.5度航向的旧实验单独造成约相当的AP70下降，适合作为首轮组合观察点。
完整组合不是全面失效边界扫描，也不保证联合误差严格单调恶化。

时间与帧集合
所有组统一排除每场景前5个记录帧，与age_sensitivity_v1保持一致，完整共2090帧。
标准OPV2V作者文档记录频率10Hz，旧采样核实记录已说明1帧名义上对应100ms；
实验权威变量仍是历史记录偏移，没有伪造连续中间帧或逐帧绝对时钟。
这表示旧观测的信息年龄，不是网络排队、计算与空口传输耗时的分项实测。

误差顺序与作用范围
1. 当前ego和当前合并GT；从t-age选取当前邻车的历史点云与历史位姿。
   没有该历史邻车就记为不可用；不借用未来观测。不会跨场景取历史。
2. 原始数据处理和混合时刻的距离门限选择先执行。
3. 在返回的数据项上，只给远端位姿估计加x/y/yaw噪声。
   对全部pairwise feature transforms和late detection transforms复用同一个agent误差。
   ego位姿精确；原始点云、局部体素、GT、clean几何和已选链路必须不变。
4. 原始CoSDH继续运行；邻车中期特征、供给信息和晚期检测均来自同一历史观测。
   当前ego需求由原算法生成，没有模拟需求反馈额外变旧。
5. 用当前合并GT评估。自车参考仅保留ego体素并保留同样合并GT，不混入远端晚期框。

链路边界
沿用旧年龄实验的混合时刻距离门限，所以不同信息年龄可以改变历史可用邻车/距离筛选。
同一信息年龄的全部空间误差组合必须有相同点云、GT、clean几何和链路指纹。
位姿噪声不能额外改变原链路；late筛选也用注入前clean变换，避免混入链路变化。
这不是跨所有年龄固定链路的纯运动错位实验，结果中明确披露这一点。

复用与保护
直接只读导入旧age_dataset.py和pose_dataset.py，不改写它们。
manifest同时验证这些依赖、旧prediction_archive.py与本目录源文件。
model config和epoch26 checkpoint必须与已验收SHA256匹配；加载权重strict=True。
每组单独进程；固定PYTHONHASHSEED=0和数据seed303，初始化后再重置预处理RNG，与旧年龄评估一致。
评估前后检查原opencood源文件、模型文件及实际参数/buffer未变。

验收与结果记录
每组保存result.json、provenance.json、frame_indices.json、frames.jsonl、predictions.zip和AP文件。
ZIP内每帧NPZ保持原预测/GT数组；避免产生数万小文件。
clean和zero的全部预测数组必须逐位一致；所有组GT和帧集合必须相同。
同年龄组固定输入和clean链路哈希必须相同。
完整评估若旧age_sensitivity_v1/runs/full_20261129_000021中的4个对照结果均存在，
自动核对clean/ego/zero/age1的帧、GT与AP；不匹配则保留证据并报失败。
若旧结果缺失，明确记录NOT_AVAILABLE，不声称旧结果复现成功。
smoke不与旧完整集AP直接比较。
summary给出相对clean和ego的AP70变化及协同收益保留率，负值照实记录。
两因素和三因素AP差分仅是聚合指标的描述性对比；不证明统计或物理机理的交互。
AP70不高于自车表示本测试点未获得该指标上的协同收益，不等于安全失效。

本地PowerShell，一行上传：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\experiments\joint_spatiotemporal_v1\upload.ps1"

服务器cosdh环境，一行解压并10帧检查：
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf joint_spatiotemporal_v1_20261206.tar.gz && python -u joint_spatiotemporal_v1/run.py --stage smoke

smoke通过后，一行后台启动完整10组（独立于SSH会话）：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/joint_spatiotemporal_v1/launch_full.py

只需回传10行PASS、zero_bitwise/prior_age_reference和最终状态行。
完整证据在runs/时间戳目录内；后台启动会打印PID、log和suite_result.json的确切路径。
full使用文件锁，避免同目录同时运行两套完整扫描；历史证据不覆盖。
本地无真实数据/CUDA，local_validation.json仅记录CPU合成验证，不声称真实检测AP。
