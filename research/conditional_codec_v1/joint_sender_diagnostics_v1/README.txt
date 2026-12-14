联合发送网络全开掩码诊断（2026-12-05）

仅评估，不训练，不修改原始CoSDH、旧研究代码、权重或结果。
复用joint_sender_v1/runs/run_20261205_002134的separate/shared两份检查点。
一次验证集遍历，五组共用每帧CoSDH特征：
1. 旧密集条件编码，复现参考。
2. separate新权重，原稀疏阈值0.50，复现参考。
3. separate同一份新权重，强制所有位置发送。
4. shared新权重，原稀疏阈值0.50，复现参考。
5. shared同一份新权重，强制所有位置发送。
全开仍保留真实摘要、内容量化、字节打包、旁信息解码、原最大值融合。
它不是关闭压缩、不是换回旧编码器，也不是伪造更高质量输入。

验证原先三组的AP/字节/位置比例、样本索引、GT及体素输入哈希，容差1e-7。
核对检查点和旧源码，确认评估前后新权重及输入文件未改变。
记录实际应用字节，含摘要/位姿/特征/位置编码/头，不含人工预算padding或无线开销。

诊断输出：
旧密集AP - 联合训练后全开AP；联合训练后全开AP - 同权重稀疏AP。
二者之和为旧密集到当前稀疏的总AP差，仅是算术分解，不是严格因果贡献比例。
全开可能偏离稀疏训练分布，AP不保证更高；遇到更低结果也照实记录。
掩码未证明专门去除了接收端已有观测，因此不使用“完全不传接收端看得到的区域”的结论。

2026-12-05用户接受后续阶段AP70下降约2个百分点作为工程取舍。
本诊断记录该阶段容差（仍相对旧密集条件编码），不改写先前1个百分点门槛下的失败结论。
单轮单种子的验证集诊断，无统计显著性或新独立测试结论。

后续时空因素研究方向（本脚本未实现）：
首先隔离发送端接收摘要的过时/错位，保持当前发送观测和接收旁信息固定，
与邻车前向特征延迟或接收解码旁信息过时区分。分别记录观测、摘要生成/到达和
检测参考时间，明确坐标系与相对变换。只使用已核实的采样时间，不凭帧数虚构毫秒。
在干净条件下确定工作点后再冻结参数做误差评估，不以扰动结果重新调阈值。

本地PowerShell一行上传：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\joint_sender_diagnostics_v1\upload.ps1"

服务器cosdh环境一行执行：
python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/joint_sender_diagnostics_v1/run_diagnostic.py --task evaluate

只回传最后五组AP/字节、两行差异、references和完成路径即可。
