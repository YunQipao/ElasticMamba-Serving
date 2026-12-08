# 阶段判断与停止条件

|问题|判断|证据与门槛|
|---|---|---|
|1. ElastiLM 风格的基础版本|CONDITIONAL GO|130M/370M 完整重排与物理切片通过 CPU 配对，A100 确认了固定请求入口和多档 Graph 执行。保留 130M batch1 Compute83 SSM 精度拒绝。正式基础发布需要独立质量验收。|
|2. Head 质量能否恢复|BLOCKED|370M 24-head 的未训练 Gradient 档距 Full +.711 nats/token，三类记忆下降。26 万预测 Token 的 LoRA 对照用于建立实际恢复结果和成本。旧 3D 的 KD 语言恢复与记忆落差仍有效。|
|3. State Dimension 和 Head 的适用资源|CONDITIONAL GO|State 优先持久 SSM 容量。130M GHOST2-96 实测 Conv+SSM 少 24.25%，在 batch32 的 256/64 请求快 7.14%。小 batch 的延迟收益较弱。Head 减少大矩阵和缓存，370M Packed75 实测 Graph 提速 9.64%。|
|4. 真实质量与资源均占优的档位|BLOCKED|370M 有经过数值门禁的静态速度点，独立发现质量还未达标。130M GHOST2-112 按同一映射完成了质量/资源配对，实测省缓存 12.12% 且请求快 3.33%。GHOST2/SPAR 112 的语言损失小，记忆区间仍未过线。单档 A100 速度或单一基座权重下降不能当成完整 serving Pareto。|
|5. 双轴相比现有方法的潜力|NO-GO（本试点组合）|130M Balanced 的语言 ΔNLL 约 .133，三个记忆探针均低于 Full，也低于同来源 State112 单轴。层保护集合单次无交集，机制仍待独立验证。普通两轴相加没有创新性。|
|6. 优先质量、共享布局或资源分配|CONDITIONAL GO（优先质量）|先复核 GHOST2/SPAR112 的记忆非劣性及 370M Head 恢复的真实能力。共享权重确有收益，共享 Graph 慢路径阻止现在做规模化吞吐主张。独立质量和明确可部署预算点出现后再重做共享布局与层预算优化。|

在选择下一阶段之前，要求 Memory112 在更大、未用于校准的关系与任务家族上提供同时置信区间，再评估实际缓存受限的多请求。State-only 的研究差异需面对 SPARE/vLLM、量化 Full 和历史 State Debt 参考。Head 路径先完成本轮小预算、同预算 Full 及同模型 Packed 组合验证。若投入后仍不能同时恢复语言与记忆，停止为单轴提速扩大训练。若双轴仍无法扩展单轴 Pareto，停止联合分配优化器。MLSys、MobiCom、ASPLOS 的主张需要混合服务实测。ICML、ICLR、NeurIPS 需要独立的新算法或机制结果。下一阶段等待审核。
