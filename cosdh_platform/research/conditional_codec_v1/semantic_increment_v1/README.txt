空间语义增量通信原型（2026-12-02）

评估复现修复（同日，原代码已在本地reports/semantic_increment_pre_eval_fix_20261202.zip留档）：
原训练后评估复用训练消耗后的随机状态。OPV2V原加载器在train=False时仍shuffle_points，
因此相同GT不保证相同体素输入；该缺陷会使dense参考AP核对失败。
现评估重新按原run.py conditional参考流程seed303、构建验证集及参考codec，
并恢复该初始化完成后的随机状态，再遍历数据。严格1e-7阈值保留。
增加预处理点云张量哈希、dense原检测头输出逐位核对及冻结感知模型状态对照。
即使参考失败，也先保存comparison.json、reference_check.json及带FAILED状态的result.json。
本地回归测试复现了旧随机流漂移和修复后点顺序一致；远程是否完全匹配仍需真实重评估。

遇到Dense AP reference differs时，不要重新训练。上传本目录修复后，服务器执行：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/semantic_increment_v1/recover_evaluation.py
它选择最近一个已保存selector.pth、training.json、三份AP YAML但未成功完成结果汇总的run目录，
打印所选路径，先从旧YAML/JSONL恢复未核验结果，再只运行--task evaluate。
旧结果/权重不覆盖，修复后的证据写入新recovery时间目录。
如需指定目录，追加--run-dir 实际路径；--inspect-only只恢复旧证据、不启动推理。

一、方向调整
用户明确要求不再主要围绕固定长度条件编码的预算扫描，转为：
发送端本地特征F_A + 已收到的接收端摘要Q_B -> 有增量任务价值的位置及压缩向量。
budget130_v1先不推进；其代码、配置和已完成历史结果保留，不删除或篡改。
原CoSDH和受控/PC5分支均不改变，新研究代码隔离在本目录。

二、实际新增内容
复用已有conditional/best.pth的SummaryNet、ConditionalEncoder、ConditionalDecoder。
第一步冻结这些已有权重及CoSDH，只训练每尺度一个空间选择器：
Concat(F_A, upsample(Q_B)) -> 1x1卷积(C+4到16) -> ReLU -> 3x3卷积(16到1) -> sigmoid。
三尺度共享设计但不共享权重，每个空间位置一个分数；p>=0.5时发送该位置全部latent通道。
原编码瓶颈仍[4,8,16]、uint8量化，不改已有码字维度，不重训三组编解码器。
本轮是已有条件编码器加可学习空间选择，不是历史缓存逐位无损增量。

发送端只读取F_A和通信解包后的Q_B，不能直接读取完整F_B或GT。
接收端仍持有完整F_B，与实际收到的稀疏latent一起解码。
由于两层3x3解码卷积，接收端仅在选中位置向外2格的影响区内使用远端重建；
其余位置保留F_B。某尺度全不选时，严格返回该尺度F_B。
没有收到数据时不使用解码器偏置/本地上下文生成的输出冒充远端补充。

三、它如何学习“没有但需要”
训练标签只有原接收端检测框，不人工指定某位置属于谁，也不按特征相等判重复。
L = 原检测损失 + 0.05 * R_soft / R_dense。
R_soft为固定反馈/位姿/头开销，加bitmap固定上界，加sum(p*C)的可微载荷估计。
bitmap在EMPTY和DENSE真实封包时会省略，因此训练估计并不等于每次实际字节。
只有sum(p*C)部分向空间选择器提供通信成本梯度，不把固定常数当作可优化码率。
真实硬掩码与真实稀疏封包用于训练前向；反向用sigmoid STE代理。
不发送的位置没有进入接收端前向；未发送的本地码值仅用于训练时开门梯度估计。
这是假定的有偏梯度估计，不能声称等于离散通信决策的真实梯度。
首批需分别确认检测损失和软通信成本都能给选择器提供非零有限梯度。

检测损失使删除有用位置受到惩罚，通信成本鼓励少发无用/冗余位置。
它学的是任务增量价值，不保证每个选中位置都“自车完全没有”，也不保证选择最优。
重复观察有时可以提升置信度或定位，不能把所有重叠都硬判为无用。
是否真正少发重叠信息，需要真实数据的掩码和任务效用证据，而非仅看网络输入定义。

四、真实传输和成本
SPI1头32B/尺度，携带形状、尺度、模式、选中数量、bitmap长度、CRC。
部分位置选中：bit-packed位置bitmap + 选中位置的完整uint8通道向量，按行主序。
全部选中：dense模式省略bitmap；全部未选中：empty头，无bitmap和特征载荷。
接收端严格按消息内容恢复位置与码值，未选中latent填浮点0，不误当成uint8码0对应的-1。
反馈摘要、相对位姿、全部消息头、bitmap和载荷全计入；取消人为应用填充。
全部选择时，收费应等于旧conditional的非填充247920B；
全部不选时仍有反馈/位姿/空消息头开销，不能声称零通信。
不包含UDP/IP、MAC、无线编码、ACK或重传；无理想带宽/设备标准性能声明。

五、初始训练设置与边界
只训练选择器1轮，单种子303，Adam lr0.001，weight_decay0。
阈值0.5，初始输出bias2.0使初始掩码接近全开，末层权重std0.001。
lambda0.05是未优化的初始研究参数，不来自标准，也不承诺50%或任何固定节省比例。
不自动搜索阈值/lambda，不增加轮数，不引入RVQ/历史/信道/MAC。
对照：同样冻结码字/摘要/检测网络，dense原路径与训练后的语义稀疏路径，以及ego参考。
只增加了选择器训练预算；不能把与旧独立编码的比较称为严格同额外训练预算比较。

六、自动输出
训练1轮后自动完整验证：AP50/70、实际平均应用字节、反馈字节、选择比例、
相对同格式dense路径的净应用节省、AP70变化、每帧检测损失增量效用及负效用比例。
所有1980帧dense融合张量必须逐位复现旧PairCodec；完整评估AP/GT也与旧结果核对。
模型权重和原CoSDH源码不变；输出少量JSON/JSONL、一个selector.pth、
一个前三帧掩码压缩文件，不生成成千上万个逐帧文件。
无论收益或下降都保存结果，不自动改算法。

本地上传（PowerShell一行）：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\semantic_increment_v1\upload.ps1"

服务器cosdh环境（单行，1轮选择器训练后自动完整验证）：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/semantic_increment_v1/run_increment.py --task run

--task smoke只训练/验证各1批，再检查10帧AP流程；不构成正式性能结论。
训练完成但评估失败时，可用--task evaluate --selector 原输出目录/selector.pth继续评估，避免重训。
--task plan只显示设置；本地CPU无数据环境不冒充服务器训练或真实AP结果。
