# Phase 9 文献与新颖性核查

**当前判断。** 跨来源混训、自然 QA、续写、重建、输出蒸馏、低秩裁剪和共享前缀均有明确先例。两条待检验的主张是物理固定的原生 Mamba‑2 State112 能否在相同成本下获得可迁移的完整答案增益，以及共享历史是否仅优化了训练执行。前者需要新来源上的答案正确性和段落依赖共同通过。后者先问同一更新的数学与数值等价，再测能够复现的成本差。

## Phase 8 的事实边界

| 已复核结果 | 对 Phase 9 的约束 |
| --- | --- |
| 130M 自然配方 D 的两个 1M 检查点在 SQuAD 派生题得 320/384 和 330/384，同预算 A 为 249/384 和 252/384，适配 Full 为 318/384 和 324/384。文章等权下相对固定 BASS112 增加 22.90 pp，370M 的两个 262k 种子平均增加 12.28 pp。 | 该评测使用四选一，支持同秩的域内效应。130M 对照提示域内差距可以用数据弥补。最低必要状态秩和完整答案泛化均需另外检验。 [原生质量结果](../phase8/NATIVE_GENERALIZATION_RESULTS.md) · [冻结协议](../phase8/PROTOCOL.md) |
| 换到 QuAC 首词元四选一，130M 两个 1M 种子由 A 的 92/200、91/200 降至 D 的 81/200、87/200。370M 两个 262k 种子都比 A 多 5/200，配对区间跨零，也未稳定优于 BASS。130M 两个 D 1M 在 LAMBADA 都为 85/192。 | 保存该负结果。新的机制和科学判断采用完整答案、源外样本和独立语言指标。Phase 8 QuAC 诊断与官方答案 span 指标口径不同。 [逐域分数](../phase8/NATIVE_GENERALIZATION_RESULTS.md) · [Phase 8 外部数值记录](../phase8/records/transfer) |
| 130M 两个 D 1M 的 96 道近距题有段落时答对 79、84 题，问题单独输入时仍答对 69、70 题，换等长无关段落时为 64、65 题。A 的相同有段落准确数是 66、66。 | 段落确实贡献部分评分增益。先验和选择格式仍可能贡献。随同问题缺段落和等长无关段落报告配对差，证据改写后需要用新的目标答案评分。 [上下文负对照](../phase8/NATIVE_GENERALIZATION_RESULTS.md#上下文负对照) |
| 130M 定额 262k 中，多样化 C 比固定模板 B 多答对 55/384 未见合成题。D 将 680 个非公共监督位置分成 QA 340、续写 170、重建 170。虽然公共 LM 位置、总位置和 CE/KD 配比固定，A 的稀疏 LM 槽使用全词表，任务槽使用四选一，教师成本也不同。 | Phase 8 无法分别归因 D 的组成，也没有等教师成本的逐目标消融。固定后缀集合、分支权重及公共 LM 计数，再分别测训练和教师的计算量。 [监督组成与成本](../phase8/TRAINING_DATA_ABLATION.md) |
| 130M 262k 开放 A/dt 后自然 QA 由 318 增到 319/384，再加门控及输出投影为 316/384，LAMBADA 由 90 降至 83/192。同事实族表格转叙述的几何重叠差移动 +0.093 和 +0.080，符号未反转，真实状态删除增量未跨尺度复现。370M 查询尾相对最强固定对照 +1.47 pp，探针与选择约 102 ms。 | 沿用 B/C+Conv 基线。将格式和删除作为评测控制。冻结在线探针、子空间反转和扩展参数路线。 [参数适配](../phase8/STATE_PARAMETER_ADAPTATION.md) · [匹配机制](../phase8/SYNTHETIC_NATURAL_MEMORY_GAP.md) · [查询压缩复验](../phase8/QUERY_COMPRESSION_RECHECK.md) |
| 两个实际评分检查点通过 FP32 Native/Packed 验收。130M 诊断缓存降 12.12%，b16 Graph 两轮分别快 4.68% 和 1.58%，常规部署质量未过。 | 将训练执行节省、推理诊断和等质部署分别记账。已有资源数字只能对应已验收的同一检查点和负载。 [资源账本](../phase8/RESOURCE_PARETO.md) · [决策](../phase8/PAPER_BRANCH_DECISION.md) · [复验计划](../phase8/NEXT_RESEARCH_PLAN.md) |

核查范围为 Phase 8 十份报告、来源清单、冻结汇总和外部评测记录。下述判定延续 Phase 8 已核查的相邻路线。 [Phase 8 文献审计](../phase8/LITERATURE_NOVELTY_AUDIT.md) · [数值汇总](../phase8/SUMMARY.json) · [来源记录](../phase8/SOURCE_LEDGER.json)

## 必读原文与实现

| 工作 | 已验证的机制与适用范围 | 对本轮的影响 |
| --- | --- | --- |
| **MRQA 2019** §2、§6 | 将 18 个数据集统一成可抽取 QA，按来源划分 6 个训练、6 个开发和 6 个最终测试数据集，报告跨来源的宏平均 F1。作者仓库提供数据格式与评测脚本。 | 组级来源留出已有先例。Phase 9 需进一步管住同底库、同文章或近重复片段的交叉，并并列报告每来源的完整答案 EM/F1 与宏平均。 [论文](https://aclanthology.org/D19-5801.pdf) · [官方数据与评测](https://github.com/mrqa/MRQA-Shared-Task-2019) |
| **UnifiedQA** §2–4 | 把抽取、生成、多选和是非题映射到统一文本生成，混合多个训练来源并测格式内未见数据集。作者仓库提供统一数据和模型入口。 | 域平衡与统一文本监督应作为对照。仅在新来源同秩、同预算增益达到要求后，才有恢复效果的实证主张。 [论文](https://aclanthology.org/2020.findings-emnlp.171.pdf) · [官方实现](https://github.com/allenai/unifiedqa) |
| **ICAE** §2.1–2.3 | LoRA 编码端把原文压成 Llama 记忆槽。预训练包含输入重建和文本续写，随后在不同指令上微调，解码端通过记忆槽读取。作者实现公开了预训练与指令微调入口。 | QA、续写和重建的组合已有直接先例。原生逐层 SSM/Conv 状态是不同的物理约束。 [论文](https://arxiv.org/html/2307.06945) · [官方实现](https://github.com/getao/icae) |
| **AutoCompressors** §3、§5–6 | 随机分段处理文档，用此前分段的软提示摘要预测后续词元，测试语言建模、压缩示例、检索和重排，也预计算摘要供复用。 | 后续语言任务监督紧凑共享历史已有先例。摘要载体及累积方式与固定原生 State112 不同。 [论文](https://aclanthology.org/2023.emnlp-main.232.pdf) · [官方实现](https://github.com/princeton-nlp/AutoCompressors) |
| **Gist Tokens** §3、§4、附录 A | 训练时以注意力掩码阻断任务原提示，条件输入和输出只能经 gist 表示访问该提示。用完整提示和去提示条件界定压缩效果，并测未见指令。 | 原历史确实不可读是检验瓶颈的必要控制。训练或评分时应记录后缀是否意外再次含答案、引用目标或完整段落。 [论文](https://arxiv.org/html/2304.08467) · [官方实现](https://github.com/jayelm/gisting) |
| **KVzip** §3–4 | 以教师强制重建原文，从重建对原前缀 KV 的注意力分数决定逐请求的淘汰。先独立压前缀、后复制给多查询，无须更新模型参数。论文用正常重建、头尾小段和仅重复提示做消融。 | 多查询复用和重建指导压缩都已有直接先例。Phase 9 可归因于新目标的部分须通过同源同后缀训练消融。 [论文](https://arxiv.org/html/2505.23416) · [官方实现](https://github.com/snu-mllab/KVzip) |
| **KV-CAT** §4–5 | 在 Transformer 继续预训练时加入稀疏 KV 和学习路由及预算损失。评测时仍使用下游优化压缩器，在固定保留率和优化预算下比较续写、检索、长文 QA。 | 压缩感知训练及等压缩优化预算已有先例。原生 112 的对照需要同时锁定物理状态、监督预算和实际教师/学生执行成本。原文及方法已验证，未定位独立作者代码入口。 [原文](https://arxiv.org/html/2605.05971) |
| **CompreSSM** 方法及附录 E | 在训练途中按 Hankel 谱做平衡截断。作者主实现覆盖 LRU，另发布选择性 Mamba 实验，选择性实例包括 IMDB 的训练中降阶。 | 训练中控制 SSM 阶数已有先例。这里从冻结预训练架构派生固定原生 112，做源外自然问答验证。 [论文](https://arxiv.org/html/2510.02823) · [作者主实现](https://github.com/camail-official/compressm) · [Mamba 实现](https://github.com/phnazari/compreSSMamba) |
| **Minitron‑SSM** §3.3–3.6 | 在混合 Nemotron 中做组感知的 Mamba 头和头内通道、FFN、宽度及层裁剪，用原教师的 logit forward KL 恢复。 | 裁剪后恢复和普通 KD 已有先例。该组剪枝的维度不同于原生 state width，不能替代同 State112 的实验对照。 [论文](https://arxiv.org/html/2504.11409) · [官方工具](https://github.com/NVIDIA/Model-Optimizer) |
| **GHOST / GHOST2** §3–4 | 以状态能量和读出贡献度估计原坐标的删除代价并重组物理维度。官方仓库提供 Mamba‑2 剪枝与校准执行路径。 | 原坐标选择与低秩物理状态已有先例，需把剪枝初始化的贡献与训练分布的增量分开。 [论文](https://arxiv.org/html/2602.11408) · [官方实现](https://github.com/Menezmic21/mamba2_ghost) |
| **BASS / HARP / SPAR** §5–6 | 两个版本均以经验可控和可观 Gramian 找旋转子空间。v1 称跨层秩分配和检索保护为 HARP，v2 将谱分配称为 SPAR，另列选配的检索保护 SPAR‑R。 | 固定均匀 BASS112 是本轮历史对照，不应等同于论文中跨层分配与检索保护同开的最佳配置。若部署账本需要两者同预算比较，应分别冻结与列名。未核实可独立复现的作者仓库。 [HARP 原文 v1](https://arxiv.org/html/2610.36617v1) · [SPAR 修订版 v2](https://arxiv.org/html/2610.36617v2) |

## 较近的相邻工作

- **Cartridges** 与本轮假设最接近。把一个固定语料库变成训练得到的 Transformer KV 对象。仅拟合原文续写容易复述，self-study 以围绕同一语料库的多种对话任务和上下文蒸馏提高多查询泛化。它针对各语料库训练缓存参数，Phase 9 更新共享模型，测试在新来源上前向形成固定原生状态。“用多种未来目标改善压缩表示”已有先例。留出的可检验差异来自状态载体、训练/推理生命周期和源外证据。 [论文 §3–4](https://arxiv.org/html/2506.06266) · [官方实现](https://github.com/HazyResearch/cartridges)
- **SCBench** 已区分同一历史的独立多请求与后续轮次写回模型输出，且两者对可复用缓存提出不同要求。Phase 9 的每个未来从同一个未改写历史状态分叉。统一混合这两类生命周期会引入先前答案和顺序因素。 [原文 §3.2 与附录 F](https://arxiv.org/html/2412.10319)
- **DisentQA** 已用反事实 QA 验证模型是否追随上下文、区分参数和文档知识。只去掉段落可能同时改变输入长度与样式，只加入无关段落也可能改变干扰强度。可以联合比较有效证据、无段落、等长无关段落与可核验答案变化。 [原文](https://aclanthology.org/2023.acl-long.559.pdf)
- **Tree Training** 与 **Prefix Sharing for Preference Tuning** 已将同一前缀的一次前向及合并反传用于计算复用。原生 Mamba 的具体难点是同时复用可微 SSM 与卷积边界状态，确保分支不互写。比较项应是训练速度、显存以及梯度与更新误差。 [Tree Training](https://arxiv.org/abs/2511.00413) · [Prefix Sharing](https://arxiv.org/abs/2410.20305) · [Prefix Sharing 实现](https://github.com/frankxwang/dpo-prefix-sharing) · [Mamba 官方实现](https://github.com/state-spaces/mamba)
- **Input-driven State Usage** 和 **Beyond State Capacity** 已分别用干预定位写入地图与门控对读写或检索的影响。外部史料重放的 **NoteBank** 及特定 Gated DeltaNet 的共享基与动态残差工作则改变了可保留的记忆和运行成本。Phase 9 固定缓存预算且不重放原文，功能差异优先解释为训练条件与任务来源的交互，不能仅凭结果定性为架构机制。 [Input-driven State Usage](https://arxiv.org/html/2607.11796) · [Beyond State Capacity](https://arxiv.org/html/2610.19709) · [NoteBank](https://arxiv.org/html/2610.15715) · [Gated DeltaNet 状态压缩](https://arxiv.org/html/2612.02307)

## 同一更新的梯度与可归因实验

设前缀状态 $s=P_{\theta}(x)$ 包含分支前各层卷积历史与 SSM 状态。对独立后缀 $y_j$ 加权计算 $L=\sum_j w_j\ell_j(s,\theta)$。链式法则给出

$$
\nabla_{\theta}L=J_{P_{\theta}}(x)^\top\!\sum_j w_j\nabla_s\ell_j+\sum_jw_j(\nabla_{\theta}\ell_j)_{s\,\mathrm{fixed}}.
$$

同一批中重复前缀并求和，或共享前缀并传播求和后的状态梯度，在相同前缀函数、初始状态、固定目标/权重、公共 LM 计数和优化器步下等价。参数随机性须关闭或逐分支对齐。共享对象须可微，无状态截断、分支间突变或跨样本统计变化。浮点次序可能产生舍入差。用同一固定参数和同一组分支验证每个有效位置的 logit/loss、可训练参数梯度、一次优化器更新，以及前缀状态梯度与分支隔离。卷积状态遗漏、历史被原地改写或 detach 造成的差异须按实现错误诊断。将每分支各自更新一次、变更 loss reduction 或给同一前缀重复计入公共 LM 会改变比较。

| 要回答的问题 | 能归因的最小对照与判定 |
| --- | --- |
| 共享历史本身改变了什么 | 与独立重算逐样本绝对配对。目标、分支和单次更新一致时，检查数值等价及混合精度/系统开销。若仅算得更便宜，归为执行优化。若在等实际成本下增加有效分支或源外效果，单列效率与采样差异。 |
| 同一历史下的未来多样性有无增量 | 同训练来源和公共 LM 配额，用等权后缀计划比较 QA、重建、续写及合并配方。记录有效监督词元、前缀/后缀处理词元、教师调用、训练壁钟和峰值，不把四选一 KL 与完整词表 KD 的样本计数视作等成本。配方去掉后缀任务后若收益消失，仍需排除词元或源混合改变的解释。 |
| 原生状态是否恢复真正源外记忆 | 固定原生 State112、同秩 BASS112、等配方 Full 和普通 KD。确认集隔离来源、文章与重复证据。先报告 Full 的任务能力和完整答案 EM/F1，再按来源和文章或段落配对，联合检查真实段落增益及反事实答案变化。只有在一个或多个冻结源外端点取得可靠、达到预设门槛的优势且语言质量受控，才能升级科学主张。 |

上述查重依据实际查阅的原文与可定位的作者实现。实现核对限于公开入口和相关算法路径，未运行第三方代码，也未据此断言未检索到的做法不存在。研究发现和部署结论以 Phase 9 冻结评测为准。

已直接核对 MRQA 的归一化、最大参考答案评分和 EM/F1 函数，UnifiedQA 的数据编码，AutoCompressors 的摘要模型实现，Gist 的掩码实现与 Cartridges 的训练入口。候选实验应按冻结协议所列规范评价。 [MRQA 评测](https://github.com/mrqa/MRQA-Shared-Task-2019/blob/master/mrqa_official_eval.py) · [UnifiedQA 编码器](https://github.com/allenai/unifiedqa/blob/master/encode_datasets.py) · [AutoCompressors 模型](https://github.com/princeton-nlp/AutoCompressors/blob/main/auto_compressor.py) · [Gist 掩码](https://github.com/jayelm/gisting/blob/main/src/data/gist.py) · [Cartridges 训练入口](https://github.com/HazyResearch/cartridges/blob/main/examples/arxiv/arxiv_train.py)
