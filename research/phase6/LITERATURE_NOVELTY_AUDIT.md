# 文献与创新性核查

| 分支 | 最接近的证据 | 本阶段检验及边界 |
| --- | --- | --- |
| 反事实原生 B/C | Causal Distillation 通过 interchange intervention 模仿教师因果行为，CompreSSM 训练中实际降阶，KV-CAT 训练缓存可压缩性。 | 这里替换前缀中的一个事实值，以同一答案 margin 的跨历史变化监督固定秩物理 B/C。用完全相同的反事实数据、模型结构和预算的普通 KD 分离目标增量。目标和范式都有先例，只有独立功能保持的增量才有投稿价值。 [Causal Distillation](https://arxiv.org/abs/2112.02505) · [CompreSSM](https://arxiv.org/abs/2510.02823) · [KV-CAT](https://arxiv.org/abs/2605.05971) |
| 未知查询的固定前缀 | GHOST 讨论全未来可观测度并以即时 C 作近似，BASS 用经验可控/可观测统计和保护层。KVzip 用重构上下文处理未知查询。 | 直接测试同一缓存后不同问题的梯度方向和实际删除代价，并严格隔离已知问题、已知答案和前缀预测。GHOST 与 BASS 本轮用继承评分作排序基线，未把 BASS 谱和 HARP 的完整端到端压缩视为同一指标。 [GHOST](https://arxiv.org/abs/2602.11408) · [BASS](https://arxiv.org/abs/2610.36617) · [KVzip](https://arxiv.org/abs/2505.23416) |
| 干预与功能子空间 | Mamba Knockout 阻断事实信息流。Beyond State Capacity 对 query-first 检索使用相关提示和门控干预。目标导向降阶和 FASC 已用输出目标或梯度构造子空间。SSD 给出同 Head 标量状态传播。 | 同一历史复制 Conv 和 SSM 缓存，不同问法和问题在同一实际坐标中比较。局部 Jacobian、有限时域传播和谱重叠工具都有直接先例。潜在新增是跨模板、关系、层和模型的可重复功能边界。 [Mamba Knockout](https://aclanthology.org/2025.acl-long.1143/) · [Beyond State Capacity](https://arxiv.org/abs/2610.19709) · [目标导向降阶](https://epubs.siam.org/doi/10.1137/110857763) · [FASC](https://aclanthology.org/2026.acl-long.2214/) · [SSD](https://arxiv.org/abs/2405.21060) |
| 连续查询 | Zoology 的 MQAR 已涵盖多查询检索。Mamba 位置效应工作用消融与扰动分辨早期、近期和干扰项。 | 固定第二问和同一状态，控制第一问的正、错、无关答复和等长填充。只有压缩与提示的交互可跨模板或任务重复时，才支持独立的记忆干扰解释。 [Zoology/MQAR](https://arxiv.org/abs/2312.04927) · [记忆位置效应](https://arxiv.org/abs/2506.15156) |

本阶段以相同模型和等预算的机制对照为主。基线继承和机制适配的判断有明确范围，论文原报告的训练、模型规模与容量结果不作本阶段复现实证。
