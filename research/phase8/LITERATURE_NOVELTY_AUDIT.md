# Phase 8 文献与新增贡献核查

| 相关工作 | 已有证据与 Phase 8 的可检验增量 |
| --- | --- |
| Minitron-SSM 和 The Mamba in the Llama | 已在混合架构验证重要性裁剪后的蒸馏与从 Transformer 向循环模型迁移。本轮检验保留 Mamba2 原生物理状态预算时，训练分布变化是否恢复独立自然任务，并以同预算 Full 控制容量解释。普通 KD 或改变数据混合本身没有新增贡献。 [Minitron-SSM v2](https://arxiv.org/abs/2504.11409) · [ModelOpt](https://github.com/NVIDIA/Model-Optimizer) · [Mamba in the Llama v4](https://arxiv.org/abs/2408.15237) · [官方实现](https://github.com/jxiw/MambaInLlama) |
| CompreSSM 与 KVzip | CompreSSM 已探索训练中降阶。KVzip 用上下文重建估计注意力 KV 条目的可移除性，并以复用同一上下文的多查询验证。这里，重建是原生 B/C 的一个训练数据成分。它须在独立自然域并以固定秩取得可重复增量才值得发展。 [CompreSSM v4](https://arxiv.org/abs/2510.02823) · [官方实现](https://github.com/phnazari/compreSSMamba) · [KVzip v2](https://arxiv.org/abs/2505.23416) · [官方实现](https://github.com/snu-mllab/KVzip) |
| GHOST、BASS/HARP 和 Input-driven State Usage | GHOST2 的主 score 使用时点上状态能量与本时点 C² 的乘积再聚合。BASS 用经验可控、可观子空间与层间谱分配。Input-driven State Usage 已在两个 Mamba2 规模报告输入依赖的模式迁移，Mamba2 分解在门控归一化前有效。Phase 8 固定相同内容和适用可见性，问“格式是否改变真实状态删除损失”，不将输入依赖或模式能量当作发现。辅助对照使用固定均匀 BASS 与 GHOST 得分的有限窗口适配。 [GHOST 原文](https://arxiv.org/html/2602.11408) · [官方实现](https://github.com/Menezmic21/mamba2_ghost) · [BASS v2](https://arxiv.org/html/2610.36617v2) · [Input-driven State Usage v2](https://arxiv.org/html/2607.11796) |
| Beyond State Capacity | Query-first 在读到事实前就提供问题。该论文仍观察到检索差距，并通过门控干预说明“相关性供选择机制使用”的困难是容量之外的重要变量。本轮同预算适配 Full 和 112 是训练方向对照。辅助 Query-first 改变整个写入过程，不能归入只在读出前压缩的生命周期。 [原文](https://arxiv.org/abs/2610.19709) |
| Zoology/MQAR、RULER、Prompt Format Sensitivity | MQAR 控制关联数和查询，RULER 改变任务复杂度和长度。提示格式敏感性已有明确证据。本轮控制同内容、长度和答案 margin，再用真实删除评估持有状态的功能。若只有普通措辞/格式差异，保持描述范围并停止独立机制主张。 [Zoology](https://arxiv.org/abs/2312.04927) · [官方实现](https://github.com/HazyResearch/zoology) · [RULER](https://arxiv.org/abs/2404.06654) · [官方实现](https://github.com/NVIDIA/RULER) · [Prompt Format Sensitivity](https://arxiv.org/abs/2310.11324) |
| On-policy distillation | 已有工作从模型自己产生的轨迹蒸馏，以减轻训练轨迹与推理轨迹失配。本轮使用冻结教师和已有前缀，连续查询给定第一答且与目标不同。结论只适用条件第二问，未用自由生成或 on-policy 轨迹。 [GKD](https://arxiv.org/abs/2306.13649) · [On-Policy Context Distillation](https://arxiv.org/abs/2602.12275) |

**查重判据。** 原生恢复线需要跨模型或自然任务、同秩固定强基线与同预算 Full 同时给出解释。机制线需要在匹配内容及提示后，几何统计预测留出的实测功能损失，或给出普通提示敏感性无法解释的状态特异性。Phase 7 的排序反转是动机，不能挪作 Phase 8 确认数据。

Minitron-SSM 的分组裁剪直接处理头与头内通道。在混合模型结构搜索中，它的轻量蒸馏已用 3.8B 词元，最终方法用更长的 forward KL 训练。其结果不能代替对原生固定状态秩和有限预算的数据分布消融。CompreSSM 的选择性 Mamba 案例在 IMDB 上从头训练，按通道在线应用保存的变换并使用实际秩内核。原生 112 希望合并静态参数，测的是预训练后保留跨域记忆的可行性。 [Minitron-SSM §3](https://arxiv.org/html/2504.11409v2) · [CompreSSM App. E](https://arxiv.org/html/2510.02823v4)

Input-driven State Usage 的写入图冻结对照使大部分迁移消失，而其时步对照影响小。Beyond State Capacity 在不同写入时机的条件下观察到早中层门控与相关性不同步。两者分别说明“模式何处活跃”和“是否把正确信息写进了状态”值得区分。Phase 8 的几何与删除设计不把一个子空间的角度变化外推为独立机制。 [状态使用机制](https://arxiv.org/html/2607.11796v2) · [Query-first 机制](https://arxiv.org/html/2610.19709)

QuAC 的真实任务是信息寻求对话中的文本 span 预测。本轮独立域仅对答案首 token 做四选一能力筛查并保留原段落，不能与官方 span 指标比较。 [QuAC](https://aclanthology.org/D18-1241/)
