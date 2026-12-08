# 文献与创新性核查

|工作|原文与实现核查|Phase 1 对照|
|---|---|---|
|ElastiLM|§3.2 通过共享前缀布局、重要性重排、锚点锁定和逐子模型 LoRA 支持请求级选择。§5.5 检查恢复数据影响。官方 09.sh 调用按基座拆分脚本，经 post_training.py 使用 Alpaca-cleaned。 [论文](https://arxiv.org/html/2409.09071v2) · [官方代码](https://github.com/yinwangsong/ElastiLM/tree/043ad233695e43b2229cf741f06c443ccd8ba9a1/LLMPruner)|离线重排、Anchor、普通 LoRA 与请求级选择已有先例。要核算双轴配置、状态兼容与共享执行。|
|MatMamba|§3.2–3.4 以 Matryoshka 多宽联合训练建立 Mamba2 前缀，允许跨层 Mix’n’Match。官方 mamba2.py 按 mrl_level 或 mixnmatch_dims 选宽度，包含对 HeadDim 的整除断言。 [论文](https://arxiv.org/html/2410.06718) · [官方代码](https://github.com/GenRobo/MatMamba/tree/3233d4c7e7652ec13f203eb7b03f339c181660f6)|固定权重后适配已有 Mamba2 的数据成本值得测量。预算加宽、混合层宽本身已有先例。|
|Mamba2/SSD|§5–7 的标量乘单位阵转移允许状态变换与递推交换，Head 增益与组共享的 B/C 要同时考虑。Conv 非线性限制可融合的状态旋转位置。 [论文](https://arxiv.org/html/2405.21060) · [Mamba2 模块](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)|映射同步 A、dt、D、gate、投影、Conv、B/C 与分组 Norm。CPU 只是独立参考。|
|SparseSSM|§3 以时间累计二阶重要性和 OBS 更新做 one-shot。§4.3 的结构化实验裁 Mamba-370M A 的列并调整 x_proj，论文的 1.72× 属于 SSM 模块；源码主入口存在 SparseSSM 路径。 [论文](https://arxiv.org/html/2506.09613) · [官方代码](https://github.com/CFinTech/SparseSSM/blob/master/main.py)|区分官方可运行基线与 Mamba2 的结构化改编，后者要单独门禁。|
|GHOST|§4.2–4.5 以经验可控性和可观测性挑选组内坐标。官方 ghost.py 与 ghost2.py 是两个实现入口。 [论文](https://arxiv.org/html/2602.11408) · [官方代码](https://github.com/Menezmic21/mamba2_ghost/tree/7e58ec7f2bfff8cf3825493e2caa93d72b6e6f0e/src/compressor)|保护组共享和同缓存对照。简单 State 坐标重要性已有直接先例。|
|BASS / SPAR|§4–5 使用完整 Gramian 提炼旋转基，SPAR 按光谱尾差分分配层间秩，SPAR-R 加检索保护。 [论文](https://arxiv.org/html/2610.36617v2)|用同一基的有序截断和真物理缓存，争取可测的部署结论。独立官方实现尚未接入。|
|Quamba2|§3–4 给出基于重排聚类和硬件内核的低比特 PTQ。作者实现含 W4A8、W4A16、W8A8 等模式。 [论文](https://arxiv.org/html/2503.22879v4) · [官方代码](https://github.com/enyac-group/Quamba)|公平优化的量化 Full 对照。另设仅量化 recurrent state 的机制基线。|
|Mamba-Shedder|§3 测组件/层/通道去除的敏感度，以部署速度验证结构压缩。 [论文](https://aclanthology.org/2025.naacl-long.195/)|已有结构敏感性与裁剪速度对照，预算需匹配实际权重/状态。|
|SinkState|§4 采用低秩状态、buffered updates、局部 SVD 与 CPU 异步合并，§5 实测混合模型延迟与状态池。 [论文](https://arxiv.org/html/2611.14246)|比较并发和状态吞吐的近邻证据，压缩方案及设备开销需按实际容量计费。|
|ESSH|§4、附录 D 训练共享谱通道与 FFN 的 two-rate tiers，各档独立导出，训练中用教师蒸馏。 [论文](https://arxiv.org/html/2609.32486v2)|已有双资源协调及两轴 ablation。普通双轴前缀与蒸馏不足以构成独立创新。|

最值得证伪的是从**同一预训练检查点**得到的计算与记忆锚点是否稳定分离，以及分离后在同质量、同驻留约束的混合请求上是否超过优化单轴。对照包括可部署的 MatMamba、较强 state 专项方法和量化 Full。至少需要单轴独立重测、另一模型验证与真实共享账本，才能评价会议级贡献。
