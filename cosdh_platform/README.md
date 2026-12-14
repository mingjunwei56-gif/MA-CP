# CoSDH 实验与研究工作区

- experiments/：8 组信息年龄、位姿、联合时空、六自由度、对齐诊断及需求反馈消融。
- research/：条件编码、锚点、几何和可靠性等研究分支，全部保留。
- runs/、reports/、evidence/：保留的原始复现、历史时空对照、研究证据和数据来源资料。
- legacy_probes/：原始模型和压缩等复现诊断脚本。
- versions/：混合历史快照，只移除已验证另有副本的文件，独有资料保留。

旧 UDP 及其依赖版本、剩余通信 releases、增量通信专属实验、通信阶段报告和同步归档已于 2026-12-14 清理。

feature_transport.py、late_transport.py、logical_transport.py、packet_codec.py 仍被现有评估代码引用，作为兼容依赖保留；保留不表示它们仍是研究主线。

原始 CoSDH 源码和模型权重位于外层对应目录。执行历史入口前核对路径和环境；MA-CP 中的本目录是版本管理副本，不会与外层同名工作目录自动同步。
