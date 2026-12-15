# 历史结论复核与研究边界

2026-12-15 检查本地 worktree 时，research/phase13 已有 e994c87385c8ee89fed396c5dabf3b1a9b704858，直接父提交是 research/phase12 的 4edb30a8ea4d5c2ee72ee4c3e71b68daf54bfa02。本轮在该分支追加传递研究。原 Phase 13 的插值、教师缓存及审稿材料仍保留，旧版协议和稿件没有改动。本地历史清单收录 Phase 1–12 的 1,761 个报告及记录文件。Phase 12 交付清单的 1,945 项通过校验。执行端重新计算了 12 个训练权重文件及 BAL/R0 六个文件的 SHA256，均与 [绑定回执](../phase12/receipts/final-quality-bindings.json)和[重放账本](../phase12/records/balanced-replay-training-costs.json)一致。原 Full 由基础模型构建，单列哈希。

审查范围限于获准交付的报告、数据表、历史失败记录、可访问代码和执行端检查点。受限的完整私有历史没有重新搬运，未对其中每次运行独立复演。原始失败不以本轮解释回填。

| 证据 | 结论及限制 | 本轮处理 |
|---|---|---|
| [P1](../phase1/QUALITY_RECOVERY.md) / [P2](../phase2/HEAD_RECOVERY_RESULTS.md) | Head 嵌套和物理切片可行，370M 旧 KD 降语言损失仍未形成通用质量点 | 结构 GO，具体恢复 RECIPE NO-GO |
| [P2](../phase2/STATE_QUALITY_CONFIRMATION.md) / [P3](../phase3/SERVING_CAPACITY_RESULTS.md) | 部分 112 质量门槛通过，256 MiB 驻留 13→15，未有稳定服务吞吐提升 | 容量 GO，调度扩展暂停 |
| [P3](../phase3/QUANTIZATION_BASELINES.md) | 暂停 INT8、活跃量化、权重量化生命周期不同 | 保留强对照，不外推 |
| [P4](../phase4/NATIVE_STATE_LEARNING.md) | 无旋转 112 可执行，百万预算六项有四项未过 | 物理 GO，功能恢复有限 |
| [P5](../phase5/FUTURE_FUNCTIONAL_ANALYSIS.md) | 已知答案梯度排序强，固定基未赢，错答对照削弱因果解释 | 固定汇总 RECIPE NO-GO |
| [P6](../phase6/COUNTERFACTUAL_STATE_LEARNING.md) | 两种子各 42 对，响应拟合误差降 0.204，双历史正确率差 0 pp [−3.13,+3.13] | 旧损失无独立收益，样本不足以否定其他干预 |
| [P7](../phase7/PROGRESSIVE_NATIVE_LEARNING.md) | 渐进对直接不足 2 pp，适配 Full 同样损失部分能力 | 不把训练效应归于秩 |
| [P8](../phase8/SYNTHETIC_NATURAL_MEMORY_GAP.md) | 改写、答案和难度混杂，原先的排序反转不稳 | 旧解释停止，保留问法对照 |
| [P9](../phase9/NATIVE_GENERALIZATION_RESULTS.md) | 同训 Native 与 BASS 的困难题差 0 pp [−4.20,+4.17]，多源未胜单源 | 匹配训练是必要对照 |
| [P10](../phase10/LOW_RANK_NATIVE_RECOVERY.md) | 370M 64 问答 48.83%→71.88%，其他功能不足，非均匀配方未赢 | 专项可行，不推断最低秩 |
| [P11](../phase11/SHARED_TRAINING_NOVELTY_AUDIT.md) | 高分支有时间与显存取舍，部分严格梯度门禁失败，Tree Training 有直接先例 | 普通共享 NOVELTY NO-GO |
| [P12 独立文章](../phase12/ARTICLE_LEVEL_BLIND_EVALUATION.md) | 各 320 页，两域均属 Wikipedia。早期无效来源不拼入。96 主排名 4/10 比较未排除 −5 pp，开放 EM 的独立通过范围保留 | 证据不足以宣称普遍等效 |
| [P12 恢复](../phase12/FUNCTION_RETENTION_ANALYSIS.md) | BAL 在多项记忆上改善，Full 和 BASS 同样受益，教师填充位置约 3.516 倍。数字负梯度 9/16，Full 亦 9/16 | 低秩特有冲突未成立，PCGrad UNTESTED |
| [P12 资源](../phase12/PAPER_READINESS.md) | 64 P10 专项排名及热请求成立，开放生成与通用记忆还有缺口 | 限定 GO，通用替换不成立 |
| [已有 P13](CAPACITY_CONFLICT_ANALYSIS.md) | 插值未解决联合缺口，按缺口采样相对普通随机六项 −0.781 至 0 pp | 两项具体配方收束 |
| [数值与硬件](QUALITY_RESOURCE_PARETO.md) | BF16 和 Nsight 有原始失败记录，大模型与其他递归架构未做本轮实测 | BLOCKED 与 UNTESTED 分列 |

本轮问题由此收窄为两项。相同历史里，错误候选在无关位置重复会不会对低维模型造成额外伤害？在局部传递式准确的前提下，对少数层做监督能否触及真实决策？
