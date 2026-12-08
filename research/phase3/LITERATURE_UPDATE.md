# 文献及强基线核查

| 来源 | 与本阶段的关系 |
|---|---|
| ElastiLM | 重要性重排、可部署的请求前档位选择与恢复训练已经提出。这里固定进入请求时的 recurrent state 布局，验证容量与排队成本。 [论文与实验](https://arxiv.org/html/2409.09071v2) · [官方代码](https://github.com/yinwangsong/ElastiLM) |
| GHOST | 依据可控/可观测代理在共享组中做坐标筛选，物理删除可避免稠密投影。机制诊断与通过 Phase 2 非劣性的等级分列。 [论文](https://arxiv.org/html/2602.11408) · [官方实现](https://github.com/Menezmic21/mamba2_ghost) |
| BASS v1 与 v2 | v1 标题为 Balanced State Subspaces for Mamba-2 State Compression。v2 标题加入 Spectral Rank Allocation，§5.3 将 SPAR 描述为基于 Hankel 谱尾误差的逐层整数秩分配，又给出以留一层 recall 探针保护的 SPAR-R。项目的 SPAR112 继续沿用 State Debt 已冻结的满秩保护六层和总秩约束。 [v1](https://arxiv.org/html/2610.36617v1) · [v2](https://arxiv.org/html/2610.36617v2) |
| SPARE | 核查时 PR #69977 仍为 Open。草案的 Granite A100 测试记录了 208→64 MiB 真实缓存 backing，投影基另外收费 27 MiB。完整跨调度验收仍有 Dense token drift。在线吞吐数据来自上游草案之前的原型。Phase 3 的紧凑执行属于机制级对照。 [实现与验收](https://github.com/vllm-project/vllm/pull/69977) |
| SinkState | 按活动/暂停状态、缓冲与局部 SVD 处理真实 serving 生命周期。其在线压缩与本项目固定每请求布局的代价不同，容量转化为服务收益的比较直接相关。 [论文](https://arxiv.org/html/2611.14246) |
| ReplaySSM | 对带宽和量化误差，使用迟延的状态写回、近期输入 replay 以及周期物化。真实 decode 内核和推测解码的证据强于只统计状态字节。 [论文](https://arxiv.org/html/2610.13778) · [代码与集成](https://github.com/Johnny-Liou/ReplaySSM) |
| Quamba2 | 分开核算权重、激活与递归存储精度。W4A16 的 Mamba2 路径可使用 FP16 Conv/SSM 状态，官方 W8A8/W4A8 存储路径需按实际分配确认。 [论文](https://arxiv.org/html/2503.22879v4) · [模型与代码](https://github.com/enyac-group/Quamba) |
| Sarathi-Serve | chunked prefill 与 stall-free batching 减少长 Prefill 阻塞 Decode。固定 SLO 下比较 Goodput 的方法可继承，本地探针以请求级排队和定期接纳为范围。 [论文](https://arxiv.org/abs/2403.02310) · [官方实现](https://github.com/microsoft/sarathi-serve) |
| Marconi | 针对混合模型的前缀命中、整块状态与缓存淘汰设计，将可复用状态的成本按计算收益与空间核算。可复用历史与新请求容量需要分列。 [论文](https://arxiv.org/html/2411.19379) · [MLSys 版](https://proceedings.mlsys.org/paper_files/paper/2025/hash/7c180af017258d239bac6248d1eb26ac-Abstract-Conference.html) |

State Debt 最新本机提交 `ce955a3` 更新了重新设计交付核验与公开映射。其研究决策仍把真实工作负载和低精度/Offloading 强控制作为条件。没有把参考项目出版授权用于本阶段。

近期 KV/SSM 联合低比特研究区分混合 Gated DeltaNet 的状态误差传播与 Falcon-H1 Mamba2 对照。其低位宽和误差反馈结果不能直接移植到这里的独立请求与单次 INT8 暂停恢复，但强化了按任务及架构核算状态容量的必要性。 [预印本](https://arxiv.org/abs/2611.38968)

State Debt 的证据驱动重构曾冻结每行 INT8 与锁页 CPU Offload 强控制，其两次启动因资源争用退出，没有质量或时延数据。本阶段沿用每个 SSM 向量独立尺度及 FP32 Conv 的基线定义，以固定请求回放补做实际对照。
