# 文献与实现核查

| 工作 | 与本项目的重叠与差异 |
|---|---|
| ElastiLM | 重排、连续前缀、多档部署与分档 LoRA 已有明确先例。官方 LLMPruner 脚本以 Alpaca-cleaned 恢复，rank 8、alpha 16、AdamW、学习率 1e-4。论文的数据规模与本轮 pilot 不在同一量级。复用恢复设置，独立记录 LM、KD、记忆以及冻结教师开销。 [论文](https://arxiv.org/html/2409.09071v2) · [锁定实现](https://github.com/yinwangsong/ElastiLM/tree/043ad233695e43b2229cf741f06c443ccd8ba9a1/LLMPruner) |
| MatMamba | 多宽度联合训练，官方 Mix’n’Match 允许逐层前缀，宽度与 HeadDim 对齐。本项目转换固定的 Mamba2 权重，比较结构选择和小预算恢复。预训练架构、数据与收敛条件不同，官方权重仅适作系统和能力参照。 [论文](https://arxiv.org/html/2410.06718) · [锁定实现](https://github.com/GenRobo/MatMamba/tree/3233d4c7e7652ec13f203eb7b03f339c181660f6) |
| GHOST | 状态坐标的可控与可观测选择和 Mamba2 支持已有官方实现。这里继承已校准的 GHOST2 嵌套坐标和独立 FP32 门禁，标为机制级适配。 [论文](https://arxiv.org/abs/2602.11408) · [锁定实现](https://github.com/Menezmic21/mamba2_ghost/tree/7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e/src/compressor) |
| BASS / SPAR | BASS 旋转子空间，SPAR 基于光谱收益分配秩，SPAR-R 保护检索敏感层。此处沿用 State Debt 的等式代理、Q 和谱，保持 Conv 后投影。项目的保护层设为满秩，等价于历史 SPARFull-112 选择与分配。 [论文](https://arxiv.org/html/2610.36617v2) |
| Quamba2 | 重排聚类、PTQ 和专用 kernel 已提供量化 Full 强对照。权重/激活量化与本轮 FP32 recurrent 容量需要并行核算。官方构建固定 PyTorch 2.4、Transformers 4.41.2，并要求指定 Triton、Mamba 和编译扩展。 [论文](https://arxiv.org/html/2503.22879v4) · [锁定实现](https://github.com/enyac-group/Quamba/tree/c474646a922d176f0c6bca0d54cf0fcda8cf9c65) |
| SparseSSM | 结构化基线删除 Mamba1 二维 A_log 的列并重建 x_proj。Mamba2 的每 Head 标量 A、联合 in_proj、共享 B/C 需要另一结构适配。原论文模块级加速不用于本项目端到端报告。 [论文](https://arxiv.org/html/2506.09613) · [结构化源码](https://github.com/CFinTech/SparseSSM/blob/1a71e7f25d8791e4be045b19e62a721d5834ac92/prune/structure_ts.py) |
| SPARE | 2026-12-08 核查时 PR #69977 仍为开放草案。A100 Granite 记录的缓存 backing storage 208→64 MiB，投影基另占 27 MiB。移植记录保留跨调度 token drift 和完整 smoke 失败。早期在线吞吐采用 RTX A6000 原型。参照 Conv 后旋转、真实缓存和多会话预算，始终区分本项目独立机制级执行和上游草案。 [RFC](https://github.com/vllm-project/vllm/issues/69854) · [草案](https://github.com/vllm-project/vllm/pull/69977) |
| SinkState | 动态低秩状态、缓冲更新和异步合并，给出状态池与吞吐对照。对静态请求 SSM 压缩的实际多会话价值构成重要参照。 [论文](https://arxiv.org/html/2611.14246) |
| ReplaySSM | 以滚动输入窗口和递归 checkpoint 减少状态带宽，涵盖低精度及推测解码。vLLM 文档已经有 ReplaySSM 后端入口，和 SPARE PR 分开核查。 [论文](https://arxiv.org/html/2610.13778) · [官方实现](https://github.com/Johnny-Liou/ReplaySSM) · [vLLM 文档](https://docs.vllm.ai/en/latest/configuration/engine_args/#use-replayssm-no-use-replayssm) |
| ESSH | 对谱与 FFN 进行多速率联合优化和蒸馏，对两资源分配已有强先例。将双轴均裁或分别加 Anchor 视为实验配置。 [论文](https://arxiv.org/html/2609.32486v2) |

潜在研究问题是固定预训练检查点上，能否从统一条件学习任务稳健的质量约束空间，并在真实缓存预算和实际延迟上获得现有单轴压缩、量化与紧凑实现无法覆盖的工作点。阶段一的静态执行、历史调度结果与阶段二的非劣性确认分别报告。构建单个紧凑推理档位的工程证据支持部署评估，无法单独建立 MLSys、MobiCom 或 ASPLOS 新贡献。

官方 Quamba2 130M W4A16 使用官方锁定 Mamba、Hadamard、CUTLASS 源和检查点。隔离环境中先复验 PyTorch 2.4.0+cu121，再解决无 GPU 编译识别、静态 cuBLAS 缺失和 PyArrow/NumPy ABI 三个失败。最终显式设 SM80，以 NVIDIA 校验过的 CUDA 12.8 静态库完成链接并固定 PyArrow 16.1.0。完整 CUDA 硬件探针和质量结果见资源报告，编译失败及回退过程留存原始私有日志。 [官方检查点](https://huggingface.co/ut-enyac/quamba2-130m-w4a16/tree/43014bbd1373746755a24975ade7957f29db7f79) · [NVIDIA 再分发清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.0.json)
