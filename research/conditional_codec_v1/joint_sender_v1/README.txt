共享条件编码与空间选择：联合训练对照 v1（2026-12-04）

只回答：共享条件特征提取，是否改善实际应用字节与检测精度的取舍？
两组均联合训练新摘要、编码、选择、解码模块，CoSDH骨干、原本地压缩及检测头冻结。
不是直接将共享联合训练与旧的冻结编码器/只训练选择器结果混为公平对照。

可解释的结构对照：
输入都是发送端特征与真实接收摘要。
主干：1x1 Conv -> ReLU -> 3x3 Conv -> ReLU，宽度沿用已有条件编码器64/32。
内容头：1x1 Conv -> Tanh；选择头：1x1 Conv -> Sigmoid。
separate：内容和选择各用一份独立参数的同结构主干。
shared：两个头共享同一份主干。
两组主干初始参数复制自同一已训练条件编码器；选择头用相同随机初始化。
因此初始编码/概率函数相同，分离组参数更多。报告实际参数量，不声称等参数量。
分离组是本次为参数共享实验构造的新对照，不是旧的hidden16选择器原样复用。

共同训练协议：
各1轮、seed303、Adam lr0.001、weight_decay0、训练阈值0.50。
损失=原检测任务损失+0.05*期望应用字节占密集字节的比例代理。
代理包含反馈、位姿、头和bitmap；固定反馈长度不随内容改变。
报告仍使用实际序列化字节，不以软选择概率充当实际开销。
使用SPI1稀疏特征和TC01摘要/位姿，与旧实验格式相同。
前向使用真实uint8量化、打包、解包；反向对量化内容和二值选择使用显式STE。
内容梯度只通过被选择的值；选择梯度是近似估计。并不声称硬选择可精确微分。
每组首批分别核对检测梯度到摘要、编码头、选择头、主干、解码器；率梯度到选择头。
确认CoSDH没有参数梯度、权重及缓冲区未变。
训练输入与标签按顺序计算哈希，两组必须相同。

评估：
只用validate，阈值0.40/0.50/0.60，两组采用同一组阈值。
共用一次点云读取/CoSDH特征提取，逐组完成实际编码和检测。
同时复现旧密集条件编码的验证AP/GT，精确容差1e-7保持不变。
密集参考字节使用真实message_bytes（247920，去掉人工固定预算padding），与旧稀疏评估一致。
每个工作点报告AP、位置比例、含反馈的真实字节，以及相对旧密集参考的精度/字节变化。
通信量可能不同；不能仅按AP高低认定结构更好。输出全部点，无论好坏。
单轮单种子研究原型，尚无统计显著性、收敛或独立测试结论。
不增加锚点、时间补偿、位姿扰动、UDP或PC5。

本地上传（PowerShell一行）：
powershell -ExecutionPolicy Bypass -File "E:\MA-SemCom\cosdh\cosdh_platform\research\conditional_codec_v1\joint_sender_v1\upload.ps1"

服务器cosdh环境完整运行（一行；两组各1轮+完整验证）：
python -u /data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/research/conditional_codec_v1/joint_sender_v1/run_joint.py --task run

可选快速环境冒烟：相同脚本 --task smoke（每组2批训练+10帧验证，不能当正式结果）。
已有两组检查点但评估失败：相同脚本 --task evaluate --trained-dir 旧运行目录。
恢复入口只评估，不重新训练；会新建输出目录，不覆盖旧结果。
训练证据：separate/training.json、shared/training.json、training_comparison.json。
检查点：separate/joint.pth、shared/joint.pth。
完整结果：result.json、validation_frames.jsonl、每组AP文件。
回传两行TRAINED参数/批次数，最后dense_reference和六个工作点及完成路径即可。
