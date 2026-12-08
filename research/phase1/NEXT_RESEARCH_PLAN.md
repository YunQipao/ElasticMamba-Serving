# 阶段判断与停止条件

|问题|判断|证据及后续门槛|
|---|---|---|
|ElastiLM 风格的基础版本|CONDITIONAL GO|固定请求执行与组内嵌套已得到 CPU 支持。正式成立需要 Native CUDA Full、物理/逻辑、Graph、两个优先规模及验证数据通过。|
|Head 质量能否恢复|BLOCKED|旧 KD 的语言恢复和召回落差明显。需要新预算阶梯、普通恢复和同预算 Full。|
|State Dimension 和 Head 的适用资源|CONDITIONAL GO|State 优先持久 SSM 容量，多会话价值待测。Head 优先核查投影权重和计算，尤其 batch16 等场景。|
|真实质量与资源均占优的档位|BLOCKED|历史静态 83% 仅有局部速度收益且质量未达标。历史紧凑档位质量达标且省缓存，当前核算含慢路径和更高热峰值。正式新项目结果仍缺。|
|双轴相比现有方法的潜力|BLOCKED|候选可构造。需要超过同质量单轴、MatMamba、BASS/GHOST 和量化 Full 的实际资源边界。普通组合本身的创新性 NO-GO。|
|下一阶段优先项|CONDITIONAL GO|先解决可测的独立物理路径与质量，再扩展共享驻留布局，最后才做资源分配优化。|

Phase 1 后续实验的先后顺序由当前假设约束。若 Head 路径没有可重复性能窗口，停止增加 Head 训练预算。State 仅省缓存时，用相同质量的多会话并发和量化 Full 验证价值。双轴达不到单轴 Pareto 边界外的新点时停止联合优化器路线。模型质量和可测硬件路径通过后，再依据部署范围评估 MLSys、MobiCom 或 ASPLOS。ICML、ICLR、NeurIPS 需要独立的算法或机制贡献。下一阶段等待审核。
