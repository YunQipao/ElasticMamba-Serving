# Phase 1 实验协议

## 范围与配置

首轮独占墙钟上限 12 小时。依次做正确性检查、未训练性能筛查、独立质量 pilot，再对少量有可用物理路径的档位训练。优先 130M 和 370M。Mamba1 作 Expanded Channel 对照，780M/1.3B 依 pilot 决定。正式 CUDA 在独立环境与冻结 checkout 执行。逐 run 登记实现、依赖、设备、输入和权重 SHA-256。

|档位|130M heads|370M heads|State Dimension|
|---|---:|---:|---:|
|Full|24|32|128|
|Compute90|22|29|128|
|Compute83|20|27|128|
|Compute75|18|24|128|
|Memory87|24|32|112|
|Memory75|24|32|96|
|Balanced|22|29|112|

表为均匀预筛目标。锚点方案登记每层真实 heads/秩、总预算和偏差。对每层每轴固定同一排序，组内取等长前缀，HeadDim 不变。先做单轴。Balanced 要求相应单轴已验收且有筛查价值。Random 用三个以上冻结种子。Gradient、Gradient+Anchor、Joint+Anchor 用独立 calibration 标签和等预算比较。SparseSSM 的结构化输出须映射到相同 Mamba2 路径。BASS 的非坐标基在 Conv 非线性后作用于 B/C。逐组验证同一冻结基的前缀，SPAR-R 与固定保护层登记实际 padding、临时区和基矩阵。

## 正确性

FP32 继承 atol=.002、rtol=.0002、relative L2≤2e-5。记录最大绝对误差、relative L2、allclose、KL、Top1，门禁用 allclose 与 relative L2。必要时复用已审核 IEEE 与精度补丁。真实 Native Full 比全宽重排，物理窄与同选择、同 Norm 分母的稠密控制配对。覆盖 Prefill、逐步 Decode、边界 Conv/SSM、批隔离、短序列、空状态、独立请求及 Graph/Eager。错误映射、漏 Conv、清零有效状态、异配置复用历史是负对照。BF16 逐配置单独通过对应门禁后进入比较。

## 数据与统计

训练、校准、发现验证、锁定确认分别登记数据修订、文档/模板族、去重聚类、tokenizer、seed 和 ID 哈希。自然语料加 LAMBADA、PIQA 与 ARC-E 可用子集。记忆至少覆盖颜色、数字和多个关系模板。固定干扰长度、答案计分、机会水平，单列 Full 能力不足格。根据发现集为主组合规划样本量。对 NLL 用配对文档重采样，对准确率用配对模板/实例族重采样，确认前冻结主检验族及同时 95% 区间。分别比较未适配 Full 与同预算适配 Full，报告语言差上界≤0.1 nats/token、各主要记忆准确率差下界≥−5pp。保留候选、完整率与失败。

## 资源与恢复

同设备、同后端、同优化、同输入和生成规则。先 batch 1/16、128/128 及 1024/128 Prefill/Decode，再扩展 4/32 和多长短混合请求。每格至少九次交错热重复，另测冷启动和独立进程峰值。记录 TTFT、TPOT、吞吐、请求时延、适配器、实际唯一权重、预打包、Conv、SSM、基矩阵、Graph 池和中间区。分别核算单一静态模型、多模型常驻、共享模型，热切换纳入适配器和调度，冷切换另计装载、编译及捕获。5% 可重复时延改善用作 pilot 投入参考，正式结论依赖独立重复和质量门槛。

只训练有可用物理路径的 Compute90/83。比较无训练、LoRA LM、LoRA 加冻结 Full 教师 KL、同预算 Full。必要时增加普通训练混合，固定总预测 Token 与固定语言预测 Token 各有对照。预测 Token 阶梯约 26 万、100 万、400 万。固定数据顺序与验证点，记录监督位置、处理总 Token、教师成本、优化器与实测训练时间。先固定 in/out projection LoRA rank 8、alpha 16、AdamW，其他参数族做独立消融。1000 万以上预算要求明确的独立恢复趋势及 pilot 成本支持。

## 预筛后的单档调整

130M 的首轮 Compute90/83 没有达到 5% 的 Graph 请求改善参考线。370M 的 Compute75 作为静态形状获得 +6.49% 中位改善，同进程重复区间为 +2.36% 至 +15.01%，因此增加 370M 24-head 的独立发现验证。只比较 Random 与 Gradient，保持原有确认门槛。性能筛查使用的随机权重排序和 Gradient 质量档分别标记。候选适配仍遵守先小预算、独立质量检查和实测成本决策。
