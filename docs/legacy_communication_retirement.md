# 剩余旧通信内容清理

2026-12-14，按用户要求清理旧通信原型及其专属日志、输出和重复归档。明确清单见 legacy_cleanup_paths.json。

## 已清理范围

- 剩余 releases/：链路预算、信道参数、消息接口、物理层参考、资源核算和旧实验审计工具。
- 已无近期研究依赖的增量编码、传输、截止时间和队列实验入口。
- runs/006–018、036–040，剩余 inc* 和 channel* 专属输出，以及根目录 inc*.log。
- 通信约束阶段报告、旧接口/通信联合评测/增量研究证据目录。
- baseline_archives/ 和 sync_transfers/ 旧通信备份与同步包。
- versions/ 中仅删除另有相同 SHA256 副本的文件。每个本地副本和服务器均重新检查副本是否存在；独有文件及混合 ZIP 保留。

## 保留与验证

experiments/ 和 research/ 整体保留，清理前后 SHA256 完全一致：原工作目录 821 个文件，MA-CP 版本管理副本 406 个文件。

原始 CoSDH、复现权重、runs/001–005 的基线、019–035 的历史年龄/位姿/联合误差结果、运动/配准结果及对应研究报告保留。CooperScene、其他数据来源与共享依赖不在删除范围。

feature_transport.py、late_transport.py、logical_transport.py、packet_codec.py 被现有评估脚本引用，因此保留；不修改消融源码来强行移除这些兼容模块。

原目录删除 70 个路径，逻辑文件大小约 105.19 MiB；MA-CP 副本删除 18 个路径，约 5.16 MiB。原始哈希清单不重建，退役范围在 baseline_guard/retired_paths.json 中单独声明。

服务器需执行单独清理脚本并得到 LEGACY_COMM_SERVER_CLEANUP_OK 回执才算完成。Git 历史保留。
