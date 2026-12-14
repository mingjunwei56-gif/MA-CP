空间选择器摘要消融（独立目录，2026-12-02）

问题：接收摘要是否帮助选择器决定哪些位置值得发送？
已有真实摘要组：1980帧，AP70约0.802051，平均76555.3应用字节，选择34.36%。
复用该组，不重新训练。新增组只将空间选择器输入的摘要置零。
条件编码器继续读取真实摘要；解码器继续读取接收端完整旁信息。
摘要仍实际编码传输、计费。不能把此组称为完全取消反馈的方案。

复用 semantic_increment_v1 已校验的训练和评估流程，运行时替换选择器输入。
原有源码、CoSDH权重和已有结果不修改。前向钩子不创建新参数、不消耗随机数。
同样从早先conditional/best.pth初始化，选择器从头训练1轮、seed303、lr0.001、
rate_weight0.05、threshold0.5、hidden16、bias2。只训练选择器，其他权重冻结。
任务检测损失+字节率正则沿用，未调整参数以迎合结果。

运行结束比对样本顺序、实际体素输入哈希、GT、ego和dense AP、反馈计费。
同时报告AP70、实际应用字节、位置选择比例。字节数不强制相同，因此不能
将AP差异独立归因于语义质量；若一组既省字节又提升AP才有直接优势证据。
一轮单种子结果仅是原型证据；结果不好也保留，不自动改模型或增加实验。
此阶段不接入PC5、丢包、时延或历史缓存。

本地上传（PowerShell一行）：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\selector_ablation_v1\upload.ps1"

远端cosdh环境执行（一行；新训练+完整验证，日志由终端输出）：
python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/selector_ablation_v1/run_control.py --task run

若评估失败但selector.pth已保存，使用本目录run_control.py --task evaluate --selector 路径。
不能直接用原run_increment.py评估无摘要组，否则会漏掉消融钩子。
ablation_provenance.json记录干预和版本；ablation_comparison.json为最终对照。
本地测试：python -m unittest discover -s 本目录 -p test_control.py -v
