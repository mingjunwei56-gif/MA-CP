原CoSDH需求反馈时空损伤实验 v1（2026-12-09）

本轮只回答
当前邻车特征和晚期框能够正确到达、正确对齐时，仅需求图过时或其位置被解释错误，会损失多少检测性能？
实施文件只在本目录，原CoSDH-main和此前实验/研究/PC5/结果不改写。
本地验证不代表已完成真实检测；等待服务器10帧和2090帧结果。

六组
native_reference：当前原始需求，无替换Communication.forward，只有不改张量的观测钩子。
zero_identity：启用替换适配器，但把原需求原样传回；逐帧预测和掩码必须等于native。
feedback_pose：当前需求，仅反馈声明的接收端位姿有误差。
feedback_age1：历史1条保存观测生成的需求，位姿准确，做正常坐标系运动换算。
feedback_joint：历史1条需求，且反馈声明的生成位姿有误差。
ego：同一当前GT上的仅自车参考，不使用远端特征或晚期框。
四个因素组合是zero_identity/feedback_pose/feedback_age1/feedback_joint。
原始压缩/供需规则/置信度平滑阈值/MaxFusion/检测头/晚期融合和epoch26权重保持不变，不训练。

需求来源与输入隔离
模型原代码使用point-count <4生成需求图（1=需要，0=不请求）。不是学习式摘要。
历史需求通过同一数据集的历史ego点云、原预处理、原SimplePointPillarScatter和阈值生成。
仅历史ego的voxel_num_points/voxel_coords/位姿进入反馈适配器；历史GT或历史特征不进入匹配。
历史样本构造会调用原标注处理，但它的标注输出全部丢弃。
历史抽取前后恢复Python/NumPy/Torch CPU随机状态，防止额外预处理改变当前或后续帧的随机抽样。
历史ego必须与当前ego身份相同，不能跨场景，缺失时明确报错，不替换为另一辆车。
当历史点云重新执行预处理时，测试期采样仍属于受控数据处理；本轮不宣称捕获了历史设备实际发出的字节。
所有组每帧复用同一当前样本，当前ego/邻车体素、GT、邻车集合和最终对齐矩阵不动。

时空定义
时间误差：反馈源索引比使用索引早1条保存观测，不直接换算为100ms，不伪造亚帧点云。
空间误差：反馈中报告的接收端生成位姿有独立高斯参数误差，x/y/z标准差各0.2m，
roll/yaw/pitch各0.5度，seed303。数组顺序[x,y,z,roll,yaw,pitch]，world平移，原CARLA角度约定。
同一receiver/frame误差跨尺度和邻车复用，pose与joint组复用同一随机实现。
backward4x4 = solve(x_to_world(reported_source_pose), x_to_world(true_current_pose))。
完整4x4先组合，再按原normalize_pairwise_tfm提取二维部分和归一化。
需求全分辨率图只重采样一次，nearest、align_corners=False、越界补0；原尺度缩放继续nearest。
源内容变旧与坐标系运动分别记录；正常运动坐标换算不是需求预测或动态目标补偿。
zero_identity直接原样传回，不做多余的单位变换采样；native不替换原通信模块方法。
记录源/报告/当前位姿、误差、源帧/使用帧、4x4/2x3、需求翻转和越界覆盖。
越界0只是实现填充，不意味着真实区域已被充分观测。
原BEV二维降维限制保留，不能把本轮称为完整3D空间补偿。

如何注入
原模型生成当前需求、压缩特征并做原warp，过程不变。
仅包装每个尺度Communication.forward的req_mask参数，将其中用于主自车匹配的第0项替换。
保留原Communication的置信度阈值、平滑、尺度缩放、供需乘法、ego强制保留和通信率计算。
因此错误需求可改变所选远端区域；当前特征数值及其warp、供给置信度和晚期单车检测不带额外误差。
原代码是在接收网格上集中计算供需掩码，且压缩解码先于最终筛选；本轮按该代码输入路径做等效诊断。
尚未传输真实需求消息，不表示已实现发送端分布式匹配或无线双向时延。
准确当前几何是本轮控制变量；未来端到端联合实验需要考虑共享定位误差的相关性。

验收
本地16项CPU测试，直接执行原Communication、Where2comm、MaxFusion、SimpleScatter、warp和位姿函数定义。
测试包含真实高斯置信度平滑分支，但检测器外壳、数据和最终输出为合成，不声称本地测得真实AP。
服务器原epoch26严格加载并冻结，运行前后检查所有权重/buffer、源码、既有参考文件哈希。
每帧native与此前原始干净基线predictions.zip逐数组核对；ego也与此前ego逐数组核对。
zero_identity与native预测和掩码逐位一致。
每个干预组每个尺度检查当前压缩特征、原始置信度、feature affine、当前req生成结果一致；
进入Communication的warp后置信度/有效区域一致；每辆邻车的原始晚期检测头输出一致。
当前batch不允许被修改。钩子/方法在正常结束或异常时恢复；只支持串行batch1，禁止重入。
完整评估还比对2090共同帧、GT/当前输入/邻车摘要和已有clean/ego AP（容差1e-7）。
参考不匹配立即报错并保留结果，不放宽阈值，亦不覆盖以前数据。

输出与结论边界
每帧所有6模式复用同一当前样本，避免重复数据读取产生不同当前输入。
frames.jsonl记录逐帧输入审计、需求时空元数据、各尺度掩码差异；每组predictions.zip保存预测和GT。
result.json汇总AP30/50/70、相对干净及ego的AP70变化、收益保留、掩码选择/翻转/漏选/多选。
选择率按多尺度远端网格位置合计，不是实际空口字节；不同尺度维数也未换算为载荷。
漏选分母为原始选中位置数，多选分母为原始未选位置数；无分母记null，不伪造0。
与原掩码不同不自动表示任务损伤或浪费，以AP共同判断。
需求图/原掩码只作为参考，不使用GT最优区域；单种子点估计，允许AP非单调或上升。
原AP是BEV多边形IoU；不是体积3D IoU。完整协议时延、丢包、反馈字节均未在本轮加入。
无论结果影响大或小都保留。暂不扩展更多等级、改需求阈值或添加补偿。

执行：每条为一行命令
Windows上传，不启动GPU：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\experiments\demand_feedback_sensitivity_v1\upload.ps1"

服务器已激活cosdh环境后，解包并后台执行smoke->evaluate；smoke失败则不启动全量：
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf demand_feedback_sensitivity_v1_20261209.tar.gz && python demand_feedback_sensitivity_v1/launch.py

服务器看进度：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/demand_feedback_sensitivity_v1/status.py

只前台运行smoke（选择此方式时不要同时启动自动全量）：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/demand_feedback_sensitivity_v1/run.py --stage smoke

本地重做CPU校验：
python "E:\MA-SemCom\cosdh\cosdh_platform\experiments\demand_feedback_sensitivity_v1\build_local.py"

服务器依赖
原模型和OPV2V、experiments/joint_spatiotemporal_v1及其旧age/pose适配器文件。
既有参考目录：joint_spatiotemporal_v1/runs/full_20261206_212103，要求partial_results/suite_result、
clean/frame_indices.json、clean/predictions.zip和ego/predictions.zip仍在。仅读取，不修改或重新打包这些旧文件。
参考若移到其他位置，run.py支持--prior-run指定；不要为绕过校验复制错误运行结果。
