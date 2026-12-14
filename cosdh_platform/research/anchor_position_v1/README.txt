锚点位置来源对照 v1（2026-12-07）

本轮问题
BEV响应质心直接作为几何锚点时，即使位姿准确，两车对应仍有约0.47米的原拟合内点残差。
本轮仅检验：保持原语义描述子和原配准不变，把锚点位置落到实际观测点，是否减少这种不一致。
这是位置来源消融，不是已经解决可重复性的新关键点网络。
代码独立在anchor_position_v1，不修改原CoSDH、anchor_summary_v1或其记录与发布清单。

三种表示
bev_reference：原v1全部BEV锚点。必须复现已完成运行的同步两组原始逐帧JSON、汇总和摘要报文。
bev_supported：保留附近存在可用观测点的同一批原锚点；坐标、描述子仍为原v1输出。
geometry_position：保留完全相同的锚点索引及原描述子，只将XY换成邻近实际观测点XY。
第二、三组的支持索引、原坐标、观测点、描述子、数量必须逐位一致；只改变最终发送坐标。
两组摘要采用等长规格后缀，实际应用字节也必须相同。原完整v1与筛选后方法不自动同码率。
改变坐标可能进一步改变匹配和RANSAC结果，这属于位置更改的总效果，不宣称是固定对应下的独立误差分解。

几何候选如何生成
直接读取模型前的processed_lidar：voxel_features(M,P,C)、voxel_num_points(M)、voxel_coords(M,4)。
使用原预处理器保存的局部原始XYZ，只读各体素前num_points个有效点，忽略padding；不使用PillarVFE输出或另车观测来生成本车候选。
坐标列沿用[agent,z,y,x]，校验真实点是否落在原体素范围，数值容差1e-3米。若不一致直接报错，不猜测坐标。
每体素至少2个有效点，取有效点中的最高Z点；只保留局部Z>=-1.0米的候选。
按原BEV锚点顺序，在0.8米范围找最近、尚未使用的候选体素代表点；无候选则两组一起去掉该锚点。
每个候选最多被使用一次，等距时按物理坐标确定顺序。
最高点、-1米高度过滤和0.8米半径均为首轮固定工程假设，不是GT静态点、3GPP规定或最优参数。
实际观测点也可能来自不同物体表面，受视角、遮挡、运动和体素截断影响，不保证比BEV质心更可重复。
只传XY，配准仍为原平面SE(2)，没有逐点高度校正或时间补偿。

保持不变
原CoSDH epoch26骨干、压缩/融合/检测头；本轮只读取原局部特征，不将新校正注入检测。
最大128点、16维INT8描述子、1厘米XY量化。
原匹配距离/描述子/比率门限，256次RANSAC、内点/空间分布/校正幅度/RMSE改善接受规则全部不变。
描述子仍在原BEV候选处提取，不在新落点重采样，避免同时改变内容表示。
不训练、不用GT选择锚点或匹配，不模拟网络，不计算AP。

实验规模
只做clean_age0和noisy_age0；相同共同集合的前10帧，seed303。
有噪声时x/y每轴高斯std0.2米，yaw高斯std0.5度。暂不加入age1。
每种方法复用原runner运行这两组，共3种表示x2组x10帧模型特征读取；不是全训练或2090帧扫描。
每个方法重新按原流程加载/冻结权重、重置数据种子；原v1同步20邻车帧必须先通过复现。
先展示原正确位姿是否被改坏，再展示有噪声组的收益，所有失败/负结果保留。

记录与判据
comparison.json记录6组结果、平均锚点数、字节、真实误差前后、准确位姿下原拟合内点残差。
另记录与RANSAC内点选择独立的代理：将所有源锚点按准确位姿投影，限制到接收网格范围，计算至接收锚点的几何最近距离。
该代理仍含遮挡/非共同观测，不是真实同物体重复率，需与覆盖数一起看。
几何支持率与锚点数必须报告，不能把筛掉困难区域带来的变化误称为位置精度提升。
只有bev_supported与geometry_position之间才是同支持集合、同描述子、同数量/字节的位置对照。
最终COMPLETED只表示执行/不可变性检查完成，不保证几何落点有效。

证据
每方法保留原结果、帧记录、summary.bin。
correspondences.zip与capture_frames.jsonl沿用只读记录器：两端实际锚点、原匹配/内点、回传报文与评估专用准确变换。
geometry_support.zip与geometry_support.jsonl保存原候选、支持索引、实际观测点XYZ及原体素/点序号，用于核对落点是否真实。
压缩ZIP减少小文件；所有离线调试证据不计入空口载荷。
原model输入、权重/缓冲、源码及旧证据不变；输出新时间戳目录，拒绝覆盖。

本地PowerShell，一行上传（不启动GPU）
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\anchor_position_v1\upload.ps1"

服务器cosdh环境，一行解压并运行
cd /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research && tar -xzf anchor_position_v1_20261207.tar.gz && python -u anchor_position_v1/run_positions.py --task smoke

只发送最后6组统计、original_sync_bitwise/support标记及ANCHOR_POSITION_ABLATION_COMPLETED。
方法内部完整日志写入各自.log，终端只打印简要结果；无需再贴全部模型加载日志。

本地校验只含合成点/体素、实际报文、原记录器嵌套及原型接口；没有真实数据/CUDA或AP结果。
