固定阈值的摘要空间选择测试（2026-12-04）

用户确定的工程标准：相对密集条件编码，AP70下降不超过1个百分点，同时减少总应用字节。
这不是统计学等效检验，也不是相对原始CoSDH的等效结论。
已有验证集摘要组满足该点估计标准：省69.12%字节、AP70下降0.843个百分点。
因此不再追加验证集阈值搜索，不训练，直接固定配置做独立test分区核验。

固定三组（不能根据本次test结果重新选阈值后仍称独立测试）：
1. dense_conditional：全部空间位置；相同条件编解码器；全部反馈费用。
2. summary_selection：真实摘要输入条件编码器和选择器；阈值0.50。
3. policy_without_summary：真实摘要仍输入编码器，仅选择器不读取摘要；阈值0.55。
摘要组和对照组复用各自已训练的一轮选择器，不再训练。
三组使用同一帧、同一有向邻车对、同一CoSDH特征和GT。
计入摘要、位姿、特征、位置编码和应用头；不包含实际无线链路、UDP/IP等开销。
主指标为AP70绝对百分点下降及总应用字节节省，不挑测试集中表现最好的方案。
两组均达标也不等于摘要具有额外收益；同时报告两个已锁定工作点的相互比较。

保持同步、准确位姿、可靠交付、双车中期融合，无远端晚期框共享。
保留原始CoSDH源码和全部旧研究目录；不把此研究路径称为完整原始CoSDH算法。
不添加锚点、信道适应或新网络，本次只核验既有方法。

读取原model/config.yaml的test_dir，要求目录不同于train/validate。
沿用nearest_pair选择有范围内邻车的样本，没有邻车的帧跳过并反映在样本索引中。
实际完成帧数由test数据决定，不假定等于1980或2170。
每帧的密集消息解码特征与原条件编码器逐位比较；记录输入和GT哈希。
核对旧检查点来源及哈希，测试前后确认旧输入文件和编解码权重不变。
完整结果存result.json、provenance.json、frame_results.jsonl及三组AP结果。
结果失败/无收益如实保存，不自动训练、不自动改阈值。

本地上传，PowerShell一行：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\summary_selection_test_v1\upload.ps1"

服务器已激活cosdh环境，一行执行完整测试：
python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/summary_selection_test_v1/run_test.py --task evaluate

可选--frames 10仅作smoke，不能给出完整测试达标结论。
只需回传最后三组AP/字节、两行criterion、observed_points和完成路径。
