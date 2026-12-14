冻结CoSDH本地目标级锚点参考：数据采集 v1（2026-12-08）

本轮定位
手工双面角点参考在当前候选池上共同覆盖不足；先保留结果，不继续放宽要求。
本轮转而检验有实体位置定义的本地检测框中心能否提供可用参考数据，不预设它一定更准确或共同可见。
这是目标级锚点参考采集，不是创新方法、完整CoAlign、时空补偿完成或新的检测性能验证。
原CoSDH、此前各分支/权重/结果全部不修改。

复用依据与严格隔离
使用已有PointPillarCommMultiscale.forward中的_ego_flag=False本地中间-晚期检测路径。
之前pose_correction.py的coalign_unweighted参考也使用该本地检测模式，本轮不运行CoAlign图优化。
本轮每次前向只提供一个agent自己的原体素，排除其他agent的行并将体素agent前缀重编号为0。
模型输入只有processed_lidar、record_len=[1]、_ego_flag=False；不提供位姿、成对变换、远端特征、融合结果、GT或速度。
原冻结骨干/压缩器/检测头保持eval。该原本地路径按既有代码use_fp16=False解码，不改成新的压缩方案。
解码只给预部署anchor_box和单位变换，沿用原score_threshold、范围筛选、方向处理和NMS。
本地解码以ego命名输出且不额外应用协同晚期融合的confidence_beta/threshold，符合既有独立检测参考流程。
参数会记录到result.json；分类score不是定位协方差，不由score伪造几何不确定性。

样本与计算
沿用原64个基础帧、8个场景、主种子303、原fit/calibration/module_holdout分组和age0工况，不新增测试数据。
原clean/pose_mixture采样器仍复现128次原特征前向，原196条记录逐位核对。
clean时额外进行最多162次单车检测（64个ego+98个远端agent-frame），统计每次实际前向与墙钟时间。
无本地体素时不伪造检测，记录空输入和空对象消息。
pose_mixture只核对单车实际输入哈希与clean完全一致并复用缓存，不再额外运行162次。
因此“clean/noisy局部输入相同”不等于做了两次独立预测并验证一致；结果明确按缓存复用解释。
新增前向之前/之后保护Python、NumPy、Torch及CUDA随机状态，使用体素/anchor副本，避免改变原流程。
新增前向发生在原特征读取hook安装之前，防止把独立前向误计为原BEV特征捕获。
运行结束仍核对原输入、模型权重/缓冲及原源码保持不变。

对象与字节
保存原NMS后本地8角点FP32+分类score FP32：每个对象25个浮点，共100字节payload。
OD01消息含agent ID、opaque frame token、checkpoint SHA、表示/坐标约定、count、完整头/元数据和CRC。
4096个对象是报文有效性上限，超限报错而不截断；不限制为128个语义锚点，不挑选更好目标。
空检测也编码真实空消息并计入大小。实际FP32编码/解码逐位核对，中心由解码后的8角点求均值。
frame token由数据集场景/帧键生成，仅用于唯一对齐；不把文件名差或假设100ms写成实测物理时间。
本轮的完整角点表示用于忠实参考，不声称是最佳摘要编码；后续若压缩为中心/尺度/航向必须另计精度与字节。
所有本地数据包仅存档，不发送UDP；另列原196条实验路由若单播接收侧对象摘要的序列化反馈字节。
该反馈字节审计不含特征、校正、ACK、session、UDP/IP/无线开销，不声称净节省或完整协议已经运行。
不能把162份本地存档总字节直接当作真实网络总流量。

输出
local_object_summaries.zip：每个本地agent-frame的OD01报文和解码后corners/scores/centers数组。
local_object_index.jsonl：场景/角色/帧/车辆、模型输入哈希、报文哈希、对象数、字节、额外前向与时间。
reproduced_pilot：原采样流程完整复现记录。
result.json：对象数量分布、空检测、局部输入缓存核对、原196条逐位核对、源码/权重/文件哈希及计算/字节口径。
该输出用于后续检查共同目标覆盖和坐标重复性，不代表当前已完成目标匹配或位姿校正。
单个目标可能提供中心、朝向、尺度等信息，不能把“原点对RANSAC至少6点”直接当作对象级优化的通用要求。
车辆目标也会运动、误检或中心偏移，本轮同步采集未解决时延或动态目标补偿。
定位不确定性仍待建模；目前只保存分类分数和几何候选，不伪称已校准。

完成判定
原计划、observables、labels、feature_schema、provenance逐字节一致，原ZIP逐数组/报文比较；容器时间戳不强求一致。
原结果非容器哈希字段一致，162份本地FP32消息解码一致，162次noisy缓存输入验证一致才给最终完成标记。
中途RELIABILITY_SCENE_DATA_PILOT_COMPLETED只是原流程结束；只有最终OBJECT_ANCHOR_CAPTURE_COMPLETED代表本轮全部检查通过。
采集完成不代表共同目标充足、定位改善或检测AP提高。

本地PowerShell一行上传
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\object_anchor_reference_v1\upload.ps1"

服务器cosdh环境一行运行
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research && tar -xzf object_anchor_reference_v1_20261208_dtypefix.tar.gz && python -u object_anchor_reference_v1/collect_objects.py --task collect

默认参考原runs/pilot_20261207_061436，输出独立新时间戳目录，不覆盖。
上传不启动GPU。实际模型/NMS验证需服务器，本地只做CPU合成/隔离/codec/发布和源码保护检查。
完成后只需发送最后OBJECT_ANCHOR_CAPTURE_COMPLETED、extra_detector_forwards和full_result三行。

2026-12-08 dtype兼容修复
服务器实际anchor_box为Double，而原delta_to_boxes3d以regression输出分配boxes并将anchor_reshaped.float()。
旧接口错误地按anchor_box.dtype生成本地单位变换，使Double矩阵与Float框在project_box3d的matmul处冲突。
修复只针对本地单位变换：device跟随reg_preds，dtype按regression、原角点旋转FP32及齐次坐标默认dtype的原运算提升规则生成。
不强制转换原anchor、回归输出，不改原postprocessor、模型权重、NMS、阈值或位姿误差设置。
新增3项回归测试，总计11项通过。测试直接从固定源码读取并执行原delta_to_boxes3d、boxes_to_corners_3d、rotate_points_along_z与project_box3d函数体。
其中明确复现旧Double矩阵/Float框的错误，并验证修复后的真实投影路径、FP32/FP64组合与原anchor不被修改。
这些是CPU函数级验证，仍不等于完整CUDA/NMS流程已通过；实际采集需服务器重跑。
旧源码与失败发布包保存在versions/before_dtypefix_20261208.zip，新包使用_dtypefix后缀防止误用旧包。
服务器失败目录不删除或覆盖；重跑默认新建时间戳目录，不能将旧部分输出当作完成。
