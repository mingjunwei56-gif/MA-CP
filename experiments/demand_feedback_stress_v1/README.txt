原CoSDH需求反馈更大位姿误差扫描 v1（2026-12-09）

目的
原需求反馈实验在xyz各std0.2m、roll/yaw/pitch各std0.5度、历史1条观测条件下AP几乎不变。
本轮保持其注入方式和所有其他设置，仅增加反馈生成位姿的不确定性，观察是否开始影响需求/选择及AP。
原弱误差结果保留，不覆盖其源码/配置/运行目录，不以制造明显性能下降为目标。
新代码在本目录，原CoSDH-main、已完成的六自由度/需求反馈/研究/PC5均不改写。

预先固定的三档高斯标准差
t05_r1：x/y/z各0.5m，roll/yaw/pitch各1度。
t1_r2：x/y/z各1m，roll/yaw/pitch各2度。
t2_r5：x/y/z各2m，roll/yaw/pitch各5度。
各轴独立零均值高斯，无硬截断；不是固定偏移，也不是三维误差模长。
这些是受控敏感性/压力测试变量，不声称对应某款设备的定位精度。
seed仍为303。复用原stream17和frame index，三档/两种年龄共用同一标准化随机样本。
一份接收端反馈的误差跨邻车和尺度复用。只改变标准差，不额外抽样，不按AP结果修改参数。

10组共用同一当前样本，避免每档重跑重复参考
native_reference：原CoSDH当前需求和准确几何。
zero_identity：原需求原样通过实验适配器，必须与native预测/掩码逐位一致。
feedback_age1：历史1条需求、反馈位姿准确；必须与上一轮逐帧预测一致。
pose_t05_r1、pose_t1_r2、pose_t2_r5：当前需求，分别加入三档位姿误差。
joint_t05_r1、joint_t1_r2、joint_t2_r5：历史1条需求，分别加入三档位姿误差。
ego：同一当前GT上的仅自车参考。
先10共同帧smoke，再2090共同帧evaluate；每场景前5条观测排除规则不变。
时间仍只有0/1条保存观测，不换算100ms，不扩大历史年龄，不生成插值点云。
本轮同时增加平移与旋转，只用于整体压力敏感性，不能单独识别某个轴的因果贡献。

原处理保持不变
复用已验收demand_feedback_sensitivity_v1的FeedbackDataset/FeedbackIntervention/geometry。
只在新StressIntervention包装器中把声明组名映射到原feedback_pose/feedback_joint并选择更大的std。
不重新实现坐标变换、需求采样、原Communication、压缩、供需规则或融合。
反馈声明的源位姿有误差，但当前特征/供给置信度/特征warp/晚期框与其变换仍准确。
历史需求从历史ego点云按原预处理、原scatter和点数<4生成；历史GT和特征不进入选择。
原抽取器恢复数据处理随机状态，避免影响当前及后续帧。
完整4x4反向组合先于原BEV降维；nearest、零填充及越界覆盖审计不变。
零干预不重复采样；准确历史需求做正常坐标系运动换算，不预测需求内容。
原模型epoch26、权重冻结、原压缩/供需阈值/最大值融合/检测头/晚期融合不变，不训练不补偿。

验收与参考
本地8项新增CPU集成测试复用原实际Communication/Where2comm/MaxFusion/scatter/warp函数，
检测器/数据外壳为合成，未在本地测真实AP。
新组标准化误差样本相同；原native/zero/age-only处理逐位相同；
所有大误差组的当前压缩特征/置信度/affine/晚期输出保持一致；异常恢复方法/配置；允许非单调AP。
服务器每帧native/ego仍核对joint_spatiotemporal_v1已完成参考ZIP。
feedback_age1每帧核对上一轮需求实验的历史需求ZIP，不用舍入AP代替逐位校验。
完整评价时native/zero/age-only/ego的AP、GT/帧集/当前输入和链接摘要还需与上一轮MATCHED。
上一轮result.json的SHA固定为cf3cbe35d25673ed467ab0eed916980d977bfbc70f7ba794b5f21222b7ae2d68，
正是已下载本地的完整结果，不把终端六位小数当完整参考。
各组当前输入与原参数/buffer/原源码/旧证据保持不变；失败保留日志和已有结果，不降低验收要求。
本轮与原弱误差分支各有运行锁；不要同时启动两个实验占用同一GPU。

记录与解释
每组保存AP30/50/70、相对干净/ego变化、掩码翻转/漏选/多选/选择率、需求翻转和越界覆盖。
逐帧记录实际六轴偏差、档位和源/报告/当前位姿、4x4/2x3变换；每组ZIP保留预测与GT。
终端只打印10组AP摘要和mask_flip，以及验收状态；完整证据写入文件。
若AP依然稳定，应记录所测范围内不敏感，不为追求性能下降继续改变算法或阈值。
需求变化小、供需掩码过滤、任务不敏感等机制需结合记录判断，不能仅凭AP归因。
原AP仍为BEV多边形IoU；掩码选择率不是实际空口字节；不是设备测量或真实反馈传输模型。

一行命令
Windows上传，不启动GPU：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\experiments\demand_feedback_stress_v1\upload.ps1"

服务器已激活cosdh环境后，解包并后台smoke->evaluate：
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments && tar -xzf demand_feedback_stress_v1_20261209.tar.gz && python demand_feedback_stress_v1/launch.py

查看进度：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/experiments/demand_feedback_stress_v1/status.py

本地重做必要校验和打包：
python "E:\MA-SemCom\cosdh\cosdh_platform\experiments\demand_feedback_stress_v1\build_local.py"

需要保留的服务器参考
experiments/joint_spatiotemporal_v1/runs/full_20261206_212103（上一轮已使用的clean/ego ZIP等）。
experiments/demand_feedback_sensitivity_v1/runs/all_20261209_174207_239809/evaluate/result.json。
同一evaluate目录的feedback_age1/predictions.zip。
这些文件只读取，不修改，亦不包含在本次上传包中。
参考目录如搬迁，run.py支持--prior-run和--weak-run；勿复制不同运行的证据绕过校验。
