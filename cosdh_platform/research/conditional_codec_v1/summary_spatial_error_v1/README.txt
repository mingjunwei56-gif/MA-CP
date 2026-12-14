摘要空间误差受控实验 v1（2026-12-05）

问题：发送端错误地理解“接收端在什么位置看到了什么”时，空间选择、通信量和检测结果如何变化？
固定使用 joint_sender_v1/runs/run_20261205_002134/separate/joint.pth，阈值0.50。
不训练。原感知网络和本次新摘要/编码/选择/解码网络全部冻结；原有文件不覆盖。
这属于新条件编码研究分支，不能将其零误差AP解释为原版CoSDH的AP。

变量与顺序
1. 接收端从当前本地特征生成摘要，沿用原uint8编解码和实际反馈字节。
2. 发送端收到摘要后，模拟摘要位置解释错误；仅对解码后的摘要做SE(2)重采样。
3. 内容编码器和空间选择器共同使用错位摘要，按原SPI1格式发出所选特征。
4. 接收端使用准确的当前本地特征辅助解码，沿用原融合与检测。
当前发送特征依然正确对齐到接收端网格。该设置隔离摘要配准误差，不代表完整车辆位姿误差。

组别：zero；xy标准差0.2、0.5、1.0米；yaw标准差0.2、0.5、1.0度。
平移为x/y各自独立零均值高斯；航向独立。每帧用一个误差，跨尺度复用。
seed303。误差按数据集索引确定；所有幅度复用标准化随机数；不消费数据加载的随机数。
平移标准差是每轴标准差，并不是径向误差。参数是敏感性试验变量，不声称对应设备或标准精度。

几何定义
原摘要在接收端坐标网格，x随列增加，y随行增加。实际ROI从模型配置读取。
将摘要内容原位置p解释为R(yaw)*p+[dx,dy]；旋转中心为接收端雷达原点。
inverse mapping，双线性采样，align_corners=False，越界补0（中性特征值，不表示确定空闲）。
原摘要不额外量化，所有变化发生在发送端本地对齐计算。zero直接返回原张量，避免插值数值差异。
粗摘要的小误差也会产生插值平滑，该影响属于本实验设置，不能全归因于空间选择。
每帧记录各尺度的差异、越界比例和边缘覆盖损失。

校验
每帧额外运行同一权重的无干预forward，与zero比较融合特征、检测输出、掩码、字节账本。
必须bitwise一致（最大绝对差0）。完整评估还必须复现既有separate_0.50的1980帧、GT、输入哈希、
AP30/50/70、实际字节、反馈字节及选择率（浮点指标容差1e-7）。
保持所有组当前点云、发送特征、本地解码旁信息、GT和邻车身份一致。
统计mask翻转率/Jaccard、AP变化、实际应用字节及其变化；允许AP非单调或上升，照实记录。
当前是validate诊断；不是新的独立测试集证明，不给误差组额外套用2个百分点合格标签。
完整跑完才描述观察到的鲁棒性；第一轮点数有限，不声称已找到精确失效边界。

本地PowerShell一行上传：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\summary_spatial_error_v1\upload.ps1"

服务器cosdh环境一行解压并做10帧smoke（7组，无训练）：
tar -xzf /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/summary_spatial_error_v1_20261205.tar.gz -C /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1 && python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/summary_spatial_error_v1/run_error.py --task smoke

smoke通过后再完整评估：
python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/summary_spatial_error_v1/run_error.py --task evaluate

输出：runs/smoke_时间戳或evaluate_时间戳；result.json、provenance.json、frames.jsonl及各组评估文件。
给助手发最终7行组别摘要、zero_identity/prior_reference和最后状态行即可，完整证据保存在目录内。
local_validation.json记录本地CPU校验；本地没有真实数据/CUDA，不声称已得到真实AP。
