# 文献与撞车核查

| 方法组 | 已有覆盖和本阶段边界 |
| --- | --- |
| SnapKV、KVzip、Query Visibility Audit | SnapKV 在可见观测窗口从注意力投票选 KV。KVzip 通过上下文重构构造查询无关保留。Visibility Audit 特别指出匹配预算下查询可见性可改变排名。请求级问题探针有明确先例。本阶段分别量一次性 SSM 投影和从空状态运行，禁止从真实答案选择。 [SnapKV](https://arxiv.org/html/2404.14469) · [实现](https://github.com/FasterDecoding/SnapKV) · [KVzip](https://arxiv.org/html/2505.23416v2) · [可见性审计](https://arxiv.org/html/2607.11942) |
| GHOST、BASS/HARP、FASC | GHOST 选状态坐标，BASS 由经验 Gramian 得到子空间和层预算，FASC 直接结合激活和目标敏感性。预测答案的边界 Jacobian 与实际状态混合属于机制适配。继承固定秩 BASS 作为对照，未重跑 HARP 的端到端保护调度。 [GHOST](https://arxiv.org/html/2602.11408) · [BASS/HARP](https://arxiv.org/html/2610.36617v2) · [FASC](https://aclanthology.org/2026.acl-long.2214/) |
| ElastiLM、MatMamba、Minitron-SSM、CompreSSM | ElastiLM 恢复弹性子网，MatMamba 用嵌套宽度，Minitron-SSM 做预训练后组级裁剪与蒸馏。CompreSSM 已训练中逐步降阶，官方 Mamba 实验基于 Mamba 1.1.4。Phase 7 在相同 SSM B/C 参数范围和平等总训练预算下尝试预训练 Mamba2 固定状态秩过渡。渐进降阶本身不新。 [ElastiLM](https://arxiv.org/abs/2409.09071) · [MatMamba](https://arxiv.org/abs/2410.06718) · [Minitron-SSM](https://arxiv.org/html/2504.11409) · [CompreSSM](https://arxiv.org/abs/2510.02823) · [实现](https://github.com/phnazari/compreSSMamba) |
| KV-CAT、Zoology、Beyond State Capacity、Mamba Knockout | 压缩感知目标、可控多查询任务及选择门控或事实流干预均有工作。潜在独立问题是同一 SSM 历史上问法与目标事实的作用能否在规模和真实段落中重复，并与真实删除损失一致。 [KV-CAT](https://arxiv.org/abs/2605.05971) · [Zoology](https://arxiv.org/abs/2312.04927) · [Beyond State Capacity](https://arxiv.org/html/2610.19709v1) · [Mamba Knockout](https://aclanthology.org/2025.acl-long.1143/) |

| 追加近邻 | 方法与当前边界 |
| --- | --- |
| *An Exact Instrument for State Usage in Selective State-Space Models, and the Input-Driven Migration It Reveals*（v2） | 已在 Mamba-2 130M/780M 证实随输入改变的模式使用。其同窗能量选择可访问被评估的 token，作为回顾性上界。论文也指出 Mamba-2 的分解精确性止于门控归一化前。单独宣称“输入使状态方向改变”已有直接先例。这里保留的问题是共享完全相同的历史、只看当前问题时，已实现的状态能量近似与答案无关的梯度压缩能否预测实际召回，以及改写与目标事实分别影响何处。项目将其门控前模式能量适配为只看提交问题的附加对照。 [原文](https://arxiv.org/html/2607.11796) |
| StateKV | 多模态视频编码按逐帧选择结果压缩跨帧状态，全文视频 token 仍用于文本解码。它进一步覆盖动态重要性的一般主张，评估对象与已有历史边界的文字召回不同。 [原文](https://arxiv.org/abs/2605.31598) |
