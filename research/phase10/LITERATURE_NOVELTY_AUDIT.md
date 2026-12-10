# 文献与新增贡献边界

核查截至 2026-12-10。关注预训练后复原、实际递归状态秩、压缩运行成本和不同任务对状态大小的依赖。下表对照作者的论文方法和可核验实现。复用冻结基、参考重写或移植作者指标均为机制适配。

| 工作 | 已覆盖 | Phase 10 仍可检验的区别 |
|---|---|---|
| GHOST / GHOST2 | 用逐时间步、逐状态坐标的可控性与可观测性信号评分，逐层开展结构化 B/C 删除。发布实现中 `ghost2` 是主算法，`ghost` 是先分别聚合的旧近似。作者代码可挂接适配器，采用作者完整实验配置和数据的复现需另做。 | 370M 历史 BASS 谱坐标是一个独立初始化。Phase 10 单独实现 GHOST2 主指标，逐层使用当前裁剪模型传播校准，明确其设备、校准文档和 Mamba 实现差异。原生物理裁剪本身已被覆盖。 [论文 §4–5](https://arxiv.org/html/2602.11408) · [作者代码](https://github.com/Menezmic21/mamba2_ghost) |
| BASS、SPAR、SPAR-R 与早期 HARP | 旋转低秩 B/C，压缩递归态。SPAR 分配边际谱尾收益，SPAR-R 用独立检索探针设层秩地板。作者明确把 Conv/SiLU 后映射的微调吸收或融合列为系统后续工作。 | 必须回答同数据、同训练预算下旋转路径与原生路径是否等质量，以及 A100 上是否存在可复验的物理优势。普通非均匀秩和检索保护属于既有对照。 [论文 v2 §5.2–5.3](https://arxiv.org/html/2610.36617v2) |
| CompreSSM | 用 Hankel 谱在训练中进行分阶段平衡截断。公开代码提供论文用的训练配置。附录 E 讨论选择性 SSM、冻结选择映射以及 Mamba 部署时保留必要变换的限制。 | 直接检验两个公开预训练 Mamba2 模型的固定物理秩与低预算恢复。仅做低秩训练或分阶段恢复没有新颖性。 [原文与附录 E](https://arxiv.org/html/2510.02823) · [作者代码](https://github.com/camail-official/compressm) |
| Minitron-SSM | 对混合模型的 Mamba 头、头内通道、嵌入维度、FFN 和深度做物理裁剪，配套激活排序与蒸馏。 | 固定上述计算结构，控制可训练 B/C 行数，单独改变同组共享的递归 State Dimension。已有裁剪加 KD 训练流程。 [论文 §3](https://arxiv.org/html/2504.11409v2) |
| ElastiLM | 重要性重排、连续前缀子模型、Anchor 和任务无关 LoRA；论文默认 rank 8、约 50M 训练 token。 | 本轮比较同秩的同预算状态训练及实际资源。预算、对象和时序能力不同，LoRA 与连续切片不作为新增。 [论文 §3.2](https://arxiv.org/html/2409.09071v2) · [作者代码](https://github.com/yinwangsong/ElastiLM) |
| KV-CAT | 对 Transformer 进行 KV 槽稀疏训练，并在多种压缩器、任务与保留比例上验证表示可压缩性。 | 预训练 Mamba2 的递归秩依赖及恢复后状态容量曲线。压缩感知训练和多任务蒸馏已有直接先例。 [论文 §4–5](https://arxiv.org/html/2605.05971v2) |
| Q-Mamba 与 Quamba2 | Q-Mamba 对状态采用解耦缩放和重建；Quamba2 联合量化投影、激活和循环输入，发布多精度部署实现。 | 位宽和递归状态秩是两种预算轴。公平对照必须区分活跃 SSM、暂停 payload 和官方权重常驻，配合各自实际质量。 [Q-Mamba 原文](https://aclanthology.org/2025.findings-acl.551/) · [Quamba2 原文](https://proceedings.mlr.press/v267/chiang25a.html) · [Quamba2 作者代码](https://github.com/enyac-group/Quamba) |
| SCBench | 按共享历史的独立请求和连续多轮区分缓存生命周期，覆盖检索、语义、全局和多任务。 | 用相同文档、真实对话历史区分固定物理秩对两类任务的影响。评测生命周期来自前作。 [论文 §2–4](https://arxiv.org/html/2412.10319) · [作者实现](https://github.com/microsoft/MInference) |
| Prefix Sharing | DPO 中复用共享前缀并用稀疏注意力掩码隔离不同分支，目标与普通独立序列等价。 | 在递归态 API 中比较同一更新的重算与分叉，实测显存和耗时。共享目标本身没有算法新增。 [论文 §3–4](https://arxiv.org/html/2410.20305) |
| LowRank-SSM | 在 Mamba2 的投影权重上用逐投影硬件敏感秩分配、FPGA 加速。其秩指权重因式分解。 | 本轮硬件门槛是实际递归状态和 SSU tile，非均匀层 rank 和硬件协同原则已有先例。 [论文 §3–4](https://arxiv.org/html/2608.02954) |
| Beyond State Capacity / Input-Driven State Usage | 前者用 query-first 和门控干预识别任务相关性信号到达滞后；后者用精确局部模态输出度量检验输入依赖及写入贡献。 | 仅从准确率和状态秩相关性不能断言容量造成全部误差。受监督功能增量须采用同预算 Full、跨尺度与实际压缩对照。 [Beyond State Capacity](https://arxiv.org/abs/2610.19709) · [Input-Driven State Usage](https://arxiv.org/abs/2607.11796) |

## 论文证据门槛

原生路线的最小新增证据是一个独立质量端点与真实资源共存的工作点，相对匹配训练的优化 BASS/SPAR 给出区间、缓存和实际延迟。已有先例覆盖初始化、裁剪、恢复训练与普通非均匀层秩，不能单独成为算法贡献。

机制路线问监督的功能取舍是否随秩改变，需用同参数范围的 Full 和低秩差分，独立文档、跨域、跨尺度重复。若现象只依赖训练任务的覆盖，保留为实证边界。参考 Prefill/Decode、暂停态与真实多轮须分开解释。

### 补充直接先例

SPARE v3（2026-11-30）同时覆盖固定 PCA、均匀与异构秩、紧凑状态写入读出和真实执行，并在混合架构评测。它加强了“普通非均匀秩＋紧凑执行”已覆盖的判断。当前 Mamba2 的同训练 BASS 与 SPAR 预算控制是可运行对照，SPARE 混合模型的论文数字不纳入本项目 Pareto。原型更新与生命周期讨论可参考既有 RFC。 [SPARE v3 §3–4](https://arxiv.org/html/2611.07552v3) · [vLLM RFC](https://github.com/vllm-project/vllm/issues/69854)

Pruning Laws 的恢复微调已经报告任务级稳健性变化。Cost-Normalized Post-Compression Adjustment 比较了 MoE 压缩后 LM、KD、不同参数范围和 GPU 成本，覆盖“分任务画恢复曲线”的普通分析。Phase 10 的解释必须来自控制参数和教师后递归秩对同一功能的差分。 [Pruning Laws §8.2](https://arxiv.org/html/2504.04342) · [MoE 调整 §4–5](https://arxiv.org/html/2609.06076)

State Debt 只读复核至本机提交 `ce955a3`。Phase 3H 的 SPARFull112 真实缓存和非劣性同时成立，但同优化速度仍慢。Phase 3I 负结果针对其既定质量匹配与 D 剂量，不能否定保持 D 的本阶段静态原生压缩。随后重构的直接 bucket 节省临时形状，Graph 仍落后于等优化 Full，且该阶段功能恢复证据仅重读旧日志，没有新训练。沿用这些范围而非改写旧停止决定。 [State Debt 公开来源](https://github.com/YunQipao/Mamba-State-Debt)
