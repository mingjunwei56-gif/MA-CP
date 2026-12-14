# PC5 停用记录

## 最终处理：已删除

2026-12-14，用户进一步明确要求直接删除。本地 pc5_deployment 已整体删除，专用代码、结果及内部归档一并删除，未额外备份。下文的保留和拦截说明仅为删除前历史记录。

公共 guard_baseline.py 和原始 protected_source_manifest.json 已迁至外层 baseline_guard/，并在 MA-CP/baseline_guard/ 提供同样入口。两份 cosdh_platform 的 Python 调用路径已更新。外层检查通过：348 个保护文件、0 changed、0 missing，未重置历史哈希。

未改动远程服务器或其他独立归档里的历史副本。

后续按用户要求同步 GitHub：远端原本没有 pc5_deployment 目录；删除仓库中的旧 PC5 规划文件 cosdh_platform/evidence/stage2_plan/pc5_deployment_decision_2026-11-23.txt，同步公共检查器及调用路径迁移。本次仅清理当前分支内容，Git 历史提交保留。下文关于“未推送”的描述为此前停用阶段的历史状态。

## 删除前记录

日期：2026-12-14。用户明确要求停止 PC5 工作分支。

- 原位置：E:/MA-SemCom/cosdh/pc5_deployment，保留原路径。
- 本地停用标记：DISABLED.json；README.txt 和 STATUS.txt 已更新。
- evaluate_online.py 与 run_recorded_pilot.py 命令行入口在加载依赖前退出，不启动后端或生成实验输出。
- 历史结果、仿真分析工具、guard_baseline.py 与通用通信模块保留。
- 原 CoSDH 扩展的部分本地检查脚本仍调用 guard_baseline.py，因此不整体移动或删除 PC5 目录。
- 检查时未发现匹配 PC5 的本地运行进程或 Windows 计划任务。
- 未连接远程服务器，不代表远程进程已停止；未推送本次修改至 GitHub。

后续主线为 MA-CP 下的 CooperScene 多方法复现。恢复 PC5 需明确重新启用，不随通用通信研究自动恢复。
