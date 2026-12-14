2026-12-02 下一项最小实验：冻结条件编码器的摘要依赖性检查

不重训，不改变旧文件，不进入RVQ、历史预测或信道阶段。
只读取现有conditional/best.pth和原第26轮CoSDH；新的脚本、证据另存。

问题：完整验证集上conditional AP70=0.810481，decoder_side=0.811535，
independent=0.801786。前两者接近，但不是相同权重/维度的纯摘要消融，
因此不能只凭这三个AP断言发送端摘要有效或无效。

本实验对同一份条件编码权重、同一个样本做三个前向分支：
normal：原量化摘要。
constant_128：摘要全部替换为真实uint8码128，对应反量化+1/255，并非精确浮点0。
spatial_shuffle：在各尺度对空间位置做固定种子的可复现置乱，所有通道共享排列。
                 保持每通道分布和通道向量，破坏空间对应关系。

所有干预在接收端发出的量化摘要处实施，重新真实封包、CRC检查和解包。
发送端只读取干预后已接收的摘要；完整本地旁信息仍只在接收解码端使用。
同一轮评估不混入其他样本/未来帧，不构造历史缓存，不以GT指导干预。
所有分支都收费同样的反馈字节及应用填充，预算保持250000B。
这不是省掉反馈的实验，也不是信道损伤实验。

记录：AP30/50/70；样本数/GT哈希；反馈与非填充字节；摘要/特征uint8码改变比例；
原始检测头输出最大差异；所有帧normal与未修改PairCodec的逐位一致性。
三个分支每帧共享一次原骨干提取；normal另做一次原codec/检测头对照检查。
若提供已有comparison.json，会核对normal的帧数、GT、AP和应用字节是否复现。
原权重/CoSDH源码前后哈希及codec参数不变检查必须通过才报完成。

解释边界：常量和置乱摘要都是训练分布之外的干预。
若损害AP，只能支持这份模型依赖摘要内容，不能直接证明反馈比独立编码更划算。
若不损害AP，说明当前模型的反馈依赖证据弱，也不能证明所有条件编码无效。
未做最优无反馈重训，未做多种子/置信区间，不作统计显著性或无线资源节省声明。

本地上传（PowerShell单行）：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\feedback_audit_v1\upload.ps1"

服务器cosdh环境运行完整验证集（单行，不训练）：
python /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/feedback_audit_v1/evaluate_feedback.py --trained-dir /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/runs/train_one_epoch_20261201_000105 --reference-json /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/runs/evaluate_one_epoch_20261201_074550/comparison.json

可选--frames 10只做10个有效样本，此时请不要传入1980帧的reference-json。
默认输出在本子目录runs/validate_时间戳；打印末尾3行比较和检查状态即可。
完整证据：result.json、frame_audit.jsonl、provenance.json、三份原AP输出YAML。
本地CPU模块检查通过不能替代服务器真实数据AP实验。
