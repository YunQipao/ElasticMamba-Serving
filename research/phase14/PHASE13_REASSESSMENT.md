# 复核对象与历史决策

本地原提交 4c463428f1142e6fa8f0e7f41130b2944764ed0e 与远端已发布的 d3d908fe1e68fcc3093aa35f5f5799bfdecdf77c 经 Git 树核对均为 3ca219155a35afc3ad966e31ae59f5ec08cb3993。原 Phase 12 的 4edb30a8 与发布史对应版本的树均为 c8b230a09a069ac9524687649fc7c77336457f7a。新分支以已脱敏的发布提交为父。原作者元数据无需重新引入。原稿、历史阈值和盲测均封存。

在已授权范围内校验 Phase 13 公开清单 39 项、内部清单 242 项，按 72 份数字记录重建九份 transfer 汇总，逐字节一致。执行端复核 Phase 12 的 18 份及 Phase 13 的 9 份训练产物。保留[历史逐阶段证据索引](../phase13/PHASE12_REASSESSMENT.md)。这些核查不能替代重跑旧训练，未搬运受限历史。

|证据与可复查位置|对应判定和限制|
|---|---|
|[P1–2](../phase2/HEAD_RECOVERY_RESULTS.md) 物理宽度成立，[P3](../phase3/SERVING_CAPACITY_RESULTS.md) 固定预算驻留 13→15，未见稳定吞吐收益|旧 Head 恢复为 RECIPE NO-GO。容量和服务吞吐是两个指标|
|[P4](../phase4/NATIVE_STATE_LEARNING.md) 原生112免旋转但百万预算六项记忆四项未过，[P5](../phase5/FUTURE_FUNCTIONAL_ANALYSIS.md) 答案梯度强而无查询固定基未胜|实现可行。固定汇总优势未成立，Oracle 不能部署|
|[P6](../phase6/COUNTERFACTUAL_STATE_LEARNING.md) 两种子各42对，双历史正确差0，[P7](../phase7/PROGRESSIVE_NATIVE_LEARNING.md) 渐进不足2 pp|短预算与特定配方的限制，不推断学习上限|
|[P8](../phase8/SYNTHETIC_NATURAL_MEMORY_GAP.md) 改写反转不稳，[P9](../phase9/NATIVE_GENERALIZATION_RESULTS.md) 同训困难题差0 pp，区间 [−4.20,4.17]|旧解释不稳，专项训练增益必须有适配 Full 和同训旋转对照|
|[P10](../phase10/LOW_RANK_NATIVE_RECOVERY.md) 64 排序48.83→71.88%，[P11](../phase11/SHARED_TRAINING_NOVELTY_AUDIT.md) 共享训练有现成先例|专项可恢复，不推导通用最低秩。普通状态路由 NOVELTY NO-GO|
|[P12 盲测](../phase12/ARTICLE_LEVEL_BLIND_EVALUATION.md) 96 主排名十项中四项未排除 −5 pp，[保持分析](../phase12/FUNCTION_RETENTION_ANALYSIS.md) 数字负梯度 Full 与低维均 9/16|统计证据不足以保证通用替代或低秩独有的梯度冲突。保留[限定实证稿](../../paper/main.md)|
|[P13 T3](../phase13/MATCHED_TRAINING_RESULTS.md) 普通监督 62/64，即使全对也至多多 3.125 pp|该样本上 +5 pp 数学不可达。carry 与普通矩阵两主端点逐例相同。旧四层配方不扩量，不能否定所有局部监督|
|[T4](../phase13/CAUSAL_INTERVENTION_REPORT.md) 四层到48层同时改变位置、层数和能量|不能定位关键层，新实验需分离预算|
|[T6、T8](../phase13/FUNCTIONAL_CAPACITY_ANALYSIS.md) T6 每域192族，候选出现与否的差中差 +26.04/+18.23 pp。T8 每域128族，值位置交换 +10.16/+16.41/−9.38 pp|两种处理分开。关系反向保留。BASS64 也敏感，原生特异性未成立|
|T8 晚位普通与 carry 错 13→8、5→4。颜色/数字 Full 平均分差下降1.642/1.686，Native64 仅约0.818/1.300|事后信号只用于生成假说。独立检验保持新对照，不回填 T3。分差平均值不等于过零概率|
|[P13 资源](../phase13/QUALITY_RESOURCE_PARETO.md)|BF16、Nsight 历史 BLOCKED。其他架构及未触发的新训练属 UNTESTED|

本次值交换沿用记录语法，早晚两种文本等长且 token 多重集相同。中性填充值和双历史对照有所调整，数值不与 T8 合并。任务、模板和同一训练种子内的多个问题均不能充当额外训练种子。
