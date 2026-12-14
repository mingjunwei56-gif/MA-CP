锚点摘要v1：只读对应记录适配器（2026-12-07）

本步只补证据，不改方法
保持原anchor_summary_v1的提取、量化、匹配、RANSAC、接受/回退参数和原CoSDH模型。
复现smoke_20261207_022644的三组各10帧：clean_age0、noisy_age0、noisy_age1。
原算法文件与原发布清单不改写；新增代码全部在capture_v1。
不训练、不扩大误差扫描、不做AP评估，不因负结果改门限。

为什么补记录
已有下载数据确认误校正与有效校正的9项质量指标范围重叠。
第8帧两种初始位姿几乎收敛到同一个有偏估计，但v1没有保存发送端锚点及具体对应，不能定位原因。
本步补齐这些离线证据，后续先核对网格坐标，再检查匹配偏差。

如何保证不改变算法
直接调用原run_geometry.main，不复制模型前向、数据处理或配准逻辑。
使用局部Python profile回调，在原register返回时复制其局部变量：
sx/sd、tx/td、initial、matches、a/b及best。
matches为原函数实际互近邻匹配，best为原函数最后保留的共识；不是重新实现一份RANSAC推测内点。
只有原函数确实进入最终拟合（audit含proposed_delta）时，才把best标为actual_refit_inlier_mask；提前回退的共识不冒充最终拟合。
回调不修改变量，不新增随机采样；发现已有Python profiler时拒绝叠加。
适配器仅支持原串行、单batch推理；异常时也恢复原绑定与profile状态。

新增记录
1. 两端实际用于匹配的锚点坐标与描述子，以及接收端量化前锚点，用于比较量化影响。
2. 原函数实际匹配索引、最终拟合内点和匹配坐标。
3. 原始估计、原函数返回变换、实际FP32回传增量应用后的变换。
4. 真正序列化的校正回传报文，不再只重建其长度。
5. 特征尺寸、体素尺寸、scatter网格和lidar_range，供坐标约定检查。
6. evaluation_only_clean_transform：只在register已返回后，原pose_error评估调用中复制准确变换；不进入匹配或接受规则。
没有新增GT静态点选择、目标ID、真实速度或未来观测。
两端锚点和准确变换仅供离线诊断，不能当作线上系统免费可用信息。

强制复现验收
先核对原运行result.json、provenance.json、frames.jsonl和30份摘要的已下载SHA256。
运行后，新的result.json、frames.jsonl及30份摘要必须与原文件字节完全相同。
新增capture_frames.jsonl的路由顺序、配准审计与原误差也逐条比较。
任何不一致就报错、写capture_failed.txt并保留输出；不自动放宽容差或覆盖旧结果。
由于原v1没存发送端数组，本步只能证明旧可观察输出逐位一致，不能声称旧发送端特征本身已有独立逐位参考。

输出
原runner的result.json、frames.jsonl、provenance.json及summary.bin按原样保留。
correspondences.zip：每邻车帧一份压缩NPZ及一份实际校正报文，集中存于一个ZIP以少占inode。
capture_frames.jsonl：记录索引、路由、网格和原拟合统计。
capture_result.json：复现验收状态、新记录哈希及原始证据哈希。
这些离线记录的大小不计入原应用通信量；原报文与字节统计必须保持一致。
本步不存完整BEV特征图/原点云，仍无法仅凭记录准确标注每个锚点是否对应动态对象。

本地一行上传（只上传观察器，不运行GPU）
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\anchor_summary_v1\capture_v1\upload.ps1"

服务器cosdh环境一行解压并复现
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/anchor_summary_v1 && tar -xzf anchor_capture_v1_20261207.tar.gz && python -u capture_v1/run_capture.py --task smoke

末尾须看到original_frames/result/summary_bitwise: True True 30及ANCHOR_CORRESPONDENCE_CAPTURE_OK，预计captured_agent_frames为30。
原runner打印ANCHOR_GEOMETRY_SMOKE_COMPLETED不代表新增复现验收完成，以最后的capture状态为准。
新输出采用时间戳目录，拒绝覆盖；完成后再下载分析，不先改变算法。

本地校验
python -m unittest discover -s cosdh_platform/research/anchor_summary_v1/capture_v1 -p test_recorder.py -v
本地仅合成数组和接口测试，没有真实数据/CUDA或新增检测AP结论。
