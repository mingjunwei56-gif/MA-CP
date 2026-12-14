CoSDH需求图：大位姿误差下年龄2～4帧测试（2026-12-10）

问题
后续特征和晚期框当前、正确对齐时，过时2/3/4条保存观测的需求图，加上XYZ各轴标准差2米、roll/yaw/pitch各轴标准差5度，是否损害协同检测？

本轮仅新增实验目录，旧需求反馈、旧大误差实验及原始CoSDH源码/权重不改。直接复用已验证的供需干预、原供需规则、原压缩器、原融合和检测头。无训练、无补偿。

8组
native_reference：原始当前需求图，无新增干预。
zero_identity：当前需求图原样送入，要求预测和掩码与native逐位一致。
pose_age0：当前需求图，2m/5度位姿误差。
joint_age1：上一条保存观测的需求图，同样2m/5度误差。
joint_age2：过时2条保存观测的需求图，同样2m/5度误差。
joint_age3：过时3条保存观测的需求图，同样2m/5度误差。
joint_age4：过时4条保存观测的需求图，同样2m/5度误差。
ego：只用当前自车，GT保持一致。

控制变量与实施
epoch26、seed303、2090条原有公共帧（仍排除每场景开头5条，不改成排除4条）。先10帧smoke，再自动完整评估。
位姿扰动是各轴独立零均值高斯，不是固定偏移、不截断。沿用seed303/当前数据索引/stream17，同帧各年龄使用同一误差向量，避免年龄比较被不同随机位姿误差干扰；不建模时间相关定位漂移。
每帧分别读取同场景t-1、t-2、t-3、t-4的原始receiver点云预处理结果，仅导出柱子点数、坐标及生成位姿。保留当前receiver身份，不跨场景、不替换成别的车。每次额外历史提取均恢复Python/NumPy/Torch CPU RNG，当前样本、后续抽样不受影响。
原始阈值4生成二值需求图。将该历史需求图按带误差的历史receiver报告位姿解释到当前receiver网格；复用全4x4组合、原生二维归一化及最近邻采样，越界填0并记录覆盖丢失。
仅替换原Communication的需求输入。当前点云、邻车特征、置信度、实际特征对齐、当前晚期检测结果及其变换、GT和链路成员不变。历史标签即使由原数据集构造，也不导出到干预或供需选择。
这测量需求内容过时的影响，不模拟反馈传输等待、消息排队或空口。年龄是保存观测差，不直接换算100/200/300/400毫秒。需求覆盖丢失单独记录；不把选择掩码比例当字节。

验收
1. native与已完成joint_spatiotemporal原clean逐帧预测一致，ego与原ego一致。
2. zero的预测及掩码逐位等于native。
3. pose_age0与上轮pose_t2_r5逐帧一致，joint_age1与上轮joint_t2_r5逐帧一致。
4. 所有反馈模式的当前特征/置信度/实际几何/晚期输出与native一致；模型参数、原源码、参考文件运行前后不变。
5. 完整评估核对GT、公共帧、当前输入及链路哈希、已知参考AP；不匹配即失败，不放宽阈值。
6. 保存AP30/50/70、相对native/同误差age0变化、需求图变化与越界、最终掩码变化、原选中位置漏选率及新增选择。每帧证据及预测ZIP保留，不写几千个独立预测文件。
允许AP非单调、略有上升或几乎不变，不以得到退化为目的改参数。

服务器依赖
已上传的demand_feedback_sensitivity_v1及demand_feedback_stress_v1源码保持原哈希。
joint_spatiotemporal_v1/runs/full_20261206_212103下的partial_results.json、suite_result.json及clean/ego证据。
demand_feedback_stress_v1/runs/all_20261209_201754_406988/evaluate下的result.json和pose_t2_r5、joint_t2_r5的predictions.zip。
旧stress完整结果此轮在服务器读取、验证状态和配置，记录实际SHA256并检查运行中不变；不声称已在本地核验该服务器文件。
run.py/evaluate_age.py可用--prior-run或--stress-run指定移动后的参考根目录。launch.py采用上述已知默认目录。

本地上传（一行PowerShell）
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\experiments\demand_feedback_age_stress_v1\upload.ps1"

服务器cosdh环境启动（一行Bash，上传后执行）
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf demand_feedback_age_stress_v1_20261211_cudafix.tar.gz && /data/weimingjun/miniforge3/envs/cosdh/bin/python demand_feedback_age_stress_v1/launch.py

进度（一行Bash）
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/demand_feedback_age_stress_v1/status.py

本地构建
python cosdh_platform/experiments/demand_feedback_age_stress_v1/build_local.py
本地CPU只验证历史路由、原始供需算子、逐位一致性及隔离，未运行真实OPV2V/CUDA/AP。源码生成器assemble_sources.py是旧版组装记录；2026-12-11修复后禁止再次调用，以免覆盖修正过的启动脚本。上传/启动不调用它。

2026-12-11 CUDA启动修复
本轮首次服务器运行在torch.cuda.is_available检查失败，尚未加载模型或计算AP。失败不是损伤实验结论；保留all_20261211_094306_438871日志。
旧启动链两处写死GPU UUID，覆盖外部选择；同时启动器先报启动成功，之后才在后台发现CUDA不可用。仅凭该错误不能确定根因是Python环境、GPU UUID、驱动或容器可见性。
修复为：CUDA_VISIBLE_DEVICES存在时原样继承（空值也不擅自改成别的GPU）；未设置才使用历史UUID。launch.py/run.py可显式--gpu选择，evaluate_age.py不再覆盖。不会自动切换GPU或转CPU跑AP。
启动前以同一Python、同一可见设备在独立子进程诊断，打印Python路径、conda环境、PyTorch版本/CUDA构建版本、CUDA可用性/设备数、nvidia-smi设备UUID列表，并验证一次微小CUDA计算。失败时保留JSON且不启动后台评估。实际计算使用的运行环境也写入provenance.json。
只诊断，不启动评估：
/data/weimingjun/miniforge3/envs/cosdh/bin/python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/demand_feedback_age_stress_v1/launch.py --diagnose-only
已确认要用物理编号0的GPU时显式选择（这是人工选择，不是程序自动回退）：
/data/weimingjun/miniforge3/envs/cosdh/bin/python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/demand_feedback_age_stress_v1/launch.py --gpu 0
status.py识别旧日志Traceback和新failure.json，明确标记失败，避免将退出状态称为仍在等待进度。
本次发布包更新为demand_feedback_age_stress_v1_20261211_cudafix.tar.gz。实验参数、历史读取、误差随机流和供需算法未改。旧包与失败结果保留。

交回结果
只需发8组AP70/变化/掩码变化和DEMAND_AGE_STRESS_EVALUATE_OK、reference、zero_bitwise及Final pipeline marker。全部细节位于evaluate/result.json和frames.jsonl。
