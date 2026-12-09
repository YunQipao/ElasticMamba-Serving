# 文献及独立创新性核查

## 原生低维状态

| 已有工作 | 直接覆盖 | Phase 5 限定问题与风险 |
| --- | --- | --- |
| CompreSSM | 训练中按 Hankel 谱判断、变换并逐步实际降阶。官方 Mamba 仓库基于 Mamba 1.1.4，在语言分类和长序列任务提供训练与固定低维对照。 | 起点是已预训练的生成式 Mamba2，仅允许物理 B/C 行及相关卷积学习，要求未知查询恢复。压缩感知训练和简单蒸馏已有高重叠，独立贡献要靠固定计算的更低秩、跨模型效果或确切资源收益。 [论文](https://arxiv.org/html/2510.02823) · [官方 Mamba 实现](https://github.com/phnazari/compreSSMamba) |
| KV-CAT | 用压缩轨迹与稠密轨迹的训练目标促进 KV 槽可压缩性，包含 masked teacher KL 和无压缩路径控制。 | 同一训练方法类别。当前比较的是 Mamba2 递归向量在真实固定秩下的写入、传递与读出。查询加权输出 KL 已有相邻思想，单独不能支持投稿。 [论文](https://arxiv.org/html/2605.05971v2) |
| GHOST / BASS | GHOST 在 Mamba2 选择坐标并物理截断。BASS 用经验联合子空间，再按层分配状态预算，保留检索敏感层。 | 从合法 GHOST 结构开始、学习在线不旋转的表示是机制适配。固定状态容量下需要击败两套对照。 [GHOST 论文](https://arxiv.org/html/2602.11408) · [官方实现](https://github.com/Menezmic21/mamba2_ghost) · [BASS v2](https://arxiv.org/html/2610.36617v2) |
| MatMamba / ElastiLM | 嵌套宽度训练，以及锚点、结构重排、连续前缀和恢复训练。MatMamba 的宽度设计覆盖 Mamba2 计算结构。 | 原生状态维度共享的实质门槛是少数具体功能被低维表示保留，同时 Full 能力和唯一权重开销可验收。多秩训练和共享前缀本身无创新。 [MatMamba 论文](https://arxiv.org/html/2410.06718) · [实现](https://github.com/GenRobo/MatMamba) · [ElastiLM 论文](https://arxiv.org/html/2409.09071v2) · [实现](https://github.com/yinwangsong/ElastiLM) |

## 未来功能压缩

| 已有工作 | 直接覆盖 | Phase 5 限定问题与风险 |
| --- | --- | --- |
| SSD 与时变降阶 | SSD 对标量乘单位矩阵的转移给出可计算分解。Sandberg/Rantzer 已证明时变系统可控与可观测平衡截断。目标导向降阶关心可观测输出及任务目标的精度。 | 累积衰减、有限时域 Gramian 和输出 Jacobian 都是已知工具。只有在真实预训练模型内，现有代理的可重复偏差与有效纠正才可能是增量。 [SSD](https://arxiv.org/abs/2405.21060) · [Mamba 官方源码](https://github.com/state-spaces/mamba) · [时变平衡截断原文](https://lucris.lub.lu.se/ws/portalfiles/portal/4812893/625601.pdf) · [目标导向模型降阶](https://doi.org/10.1137/110857763) |
| GHOST / BASS/SPAR | GHOST 理论中已经引入未来传播后的读出 Hessian，其实现采用即时 C 近似。BASS 已在经验写入/读出与 Hankel 谱上优化，保护变体会对单层压缩进行独立检索探针。 | 对 GHOST 即时近似的直接压力测试，区分同轨迹读出、按层扰动和真实答案边际。稳定低成本收益是必要条件。 [GHOST §3](https://arxiv.org/html/2602.11408) · [BASS v2 检索探针](https://arxiv.org/html/2610.36617v2) |
| Beyond State Capacity | 用 query-first 电话簿、局部相关标记、写入与遗忘过渡以及门控干预解释检索失效。原文使用预训练和指令模型。 | 本轮 query-last 实验只用离线已知问题校准固定映射，检验未来未知查询。因果干预思路重叠高，差异集中在压缩方向选择及对未知模板的预测。 [论文及实验](https://arxiv.org/html/2610.19709v1) |
| KVzip / Zoology | KVzip 以复述原文的查询无关方案推断 KV 重要性。Zoology 用 MQAR 测多事实多问题，按长度与结构考察召回。 | 当前实现采用受控自然语言合成任务和条件第二查询，非官方 MQAR 复现。跨尺度机制要看自然上下文与相同预算的对照。 [KVzip](https://arxiv.org/html/2505.23416v2) · [官方实现](https://github.com/snu-mllab/KVzip) · [Zoology](https://arxiv.org/html/2312.04927) |
| SinkState | 逐状态动态 SVD 与混合模型中的实际低秩存储。 | 状态按需压缩和资源收益已有竞争。固定离线映射在新问题上的功能证据与不同执行成本才具有比较意义。 [论文](https://arxiv.org/abs/2611.14246) |

本阶段对照采用历史真实配置或机制级适配，没有声称复现上述论文的完整训练、数据或服务实验。进一步比较前须核对目标版本与官方实现细节。
