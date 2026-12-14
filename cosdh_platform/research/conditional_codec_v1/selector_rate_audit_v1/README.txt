空间选择器相近通信量对照 v1（2026-12-02）

目的：已有摘要组AP70=0.802051、平均76555.3应用字节。
不读取摘要的选择器AP70=0.805404、平均117465.1应用字节。
降低后者的发送量，观察精度变化。两组编码器始终读取真实摘要，均计反馈。

仅推理，不训练；不更新权重、原CoSDH代码或已完成实验。
固定阈值0.50/0.55/0.60/0.70；0.50重放作一致性核对，其余三档为新实验。
一次遍历1980个验证样本，每帧共用原始点云、位姿及CoSDH特征提取。
每个阈值仍真实编解码稀疏消息并完成检测。完整记录摘要、特征、索引、头及位姿字节。
目标字节数取已有摘要组的精确JSON，不使用控制台舍入值。
记录所有档位，无论好坏。按实际平均字节最接近选择对照，不按AP挑最好结果。
相对字节差<=2%仅标为NEAR_RATE，仍显示差值；不声称严格等码率。
若不接近，标为NOT_RATE_MATCHED，不插值出虚构AP，不自动追加实验。
这个2%是本次报告的比较容差，不是通信标准或物理模型参数。
验证集结果不能代替独立测试集评估；无训练收敛或统计显著性结论。

严格核对：模型/配置/旧代码与已有实验的哈希；原阈值0.50的AP及计费；
样本顺序、体素输入哈希、GT；全部推理结束后编解码权重和输入文件不变。
失败保存已算结果并标REFERENCE_FAILED，不输出有效对照结论。

默认复用远端目录：
selector_ablation_v1/runs/no_policy_summary_20261202_042926
读取其中selector.pth，以及provenance/ablation_provenance/result等证据。
摘要组从上述ablation_provenance.json的baseline_result定位，不重跑。

本地PowerShell一行上传：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\selector_rate_audit_v1\upload.ps1"

远端已激活cosdh环境，一行执行：
python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/selector_rate_audit_v1/run_audit.py --task evaluate

输出目录自动加时间戳，既有目录拒绝覆盖。
最终发送四条threshold结果、reference_0.50核对行、nearest_threshold行及完成路径即可。
