# ElasticMamba-Serving

探索从预训练 Mamba 构建请求级固定配置的弹性子模型。Head 控制内部计算宽度，State Dimension 控制递归状态容量。每个请求在 Prefill 前固定配置，Decode 沿用同一配置。多轮会话沿用原模型与状态布局，改变配置则从空状态重算历史并计费。

[Phase 1 研究目录](research/phase1/)包含协议、结果、来源映射和阶段判断。当前覆盖 Mamba2 FP32 CPU 参考、A100 原生 CUDA 数值门禁、静态性能与两档共享切换试点。其中性能数字属于 Phase 1 的试点。

[Phase 2 研究目录](research/phase2/)包含 State112 独立非劣性确认、370M Head 结构与恢复实验、紧凑状态执行及资源容量对照。BASS112 和 SPAR112 在 130M 上通过语言和三类记忆的主确认。GHOST2-112 的语言合格，记忆未达预设门槛。BASS112 和 SPAR112 在 256 MiB recurrent 缓存预算下实际运行 15 个会话，Full 为 13 个。两个紧凑档的正式延迟高于同形状的最快 Full。最终适用范围见 [Phase 2 决策](research/phase2/NEXT_RESEARCH_PLAN.md)，实验顺序与修复见 [项目实验日志](LOG.md)。

[Phase 4 研究目录](research/phase4/)验证了共享分组状态基、固定秩未来读出校准和完整秩 Residual 变换。原生低维 B/C 学习保留为最接近实际资源门槛的候选。研究结论及覆盖范围见 [Phase 4 决策](research/phase4/NEXT_RESEARCH_PLAN.md)。

## 复现

Python 3.9、NumPy 2.0.2。加载公开权重额外使用 PyTorch 2.8.0。

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m unittest discover -s tests -v
    .venv/bin/python -m pip install torch==2.8.0
    .venv/bin/python -m elasticmamba.checkpoint_gate --checkpoint /path/to/pytorch_model.bin --config /path/to/config.json --revision MODEL_REVISION --output /path/to/new-result.json

权重与配置可从 [官方 Mamba2-130M](https://huggingface.co/state-spaces/mamba2-130m/tree/3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49) 获得，输入 SHA-256 与结果一起保存。结果文件使用独占创建，复验时指定新文件名。

## CUDA 筛查

已验收环境使用 A100、CUDA 12.8、PyTorch 2.7.0a0+7c8ec84dab.nv25.03、Triton 3.3.1、mamba-ssm 2.3.2.post1、causal-conv1d 1.6.0。在独立环境中预先准备兼容依赖，另设项目级 Triton/CUDA 编译缓存。把官方权重及 config 放于同一只读目录，运行以下命令。

    TRITON_F32_DEFAULT=ieee python -m elasticmamba.cuda_screen --model /path/to/model --batch 16 --output /path/to/new-run
    python -m elasticmamba.summarize timing /path/to/new-run

源代码版本及权重哈希见 [来源清单](research/phase1/SOURCE_LOCK.json)。其他试点入口包括 cuda_quality、cuda_lambada、cuda_state_quality。数据划分、资源比较规则与已知失败分别见 [协议](research/phase1/PROTOCOL.md) 和 [实验日志](research/phase1/LOG.md)。

## Phase 2 复验

读取 [协议](research/phase2/PROTOCOL.md) 和 [State 质量确认](research/phase2/STATE_QUALITY_CONFIRMATION.md)。确认语料按 [冻结书目顺序](research/phase2/gutenberg-index.txt) 从 Project Gutenberg 公开文本准备为 `BOOK_ID.txt`。预训练权重、分词器、固定 GHOST2 坐标、BASS 子空间和 SPAR 保护层按结果元数据中的 SHA256 校验，运行路径由本地环境指定。

    python -m elasticmamba.phase2_state --help
    python -m elasticmamba.phase2_stats research/phase2/results/confirmation
    python -m elasticmamba.phase2_head_select research/phase2/results/head-screen research/phase2/results/head-shapes
    python -m elasticmamba.phase2_benchmark --help

补充入口包括 `phase2_anchor`、`phase2_supplement` 和 `phase2_precision`。公开结果包含样本 ID、计数、数值门禁、计时和来源哈希。所有模型按单请求的固定宽度和固定状态布局运行。

## Phase 3 状态执行和服务容量

[Phase 3 研究目录](research/phase3/)记录 A100 执行分解、同缓存容量吞吐、固定 SLO 真实 GPU 到达回放、独立长距确认和量化对照。主要入口如下，输入文件按 [冻结协议](research/phase3/PROTOCOL.md) 准备。

    python -m elasticmamba.phase3_profile --help
    python -m elasticmamba.phase3_serving --help
    python -m elasticmamba.phase3_long --help
    python -m elasticmamba.phase3_summary research/phase3/results/serving

同一请求固定模型配置。获得更多驻留槽位与获得更高的 SLO Goodput 分别验收。 [阶段判断](research/phase3/NEXT_RESEARCH_PLAN.md)


## Phase 4 复验

读取 [冻结协议](research/phase4/PROTOCOL.md) 和 [实验锁定清单](research/phase4/EXPERIMENT_LOCK.json)。`phase4_screen` 分开运行 State 与 Residual，`phase4_fused_screen` 对照同一分组基的执行实现，`phase4_followup` 读取独立书目与固定基，`phase4_native_learning` 运行状态学生。公开结果包括配对质量分数、数值门禁和 CUDA 资源账本。模型权重与书籍正文留在私有实验目录。

    python -m elasticmamba.phase4_algebra
    python -m elasticmamba.phase4_stats --help
    python -m elasticmamba.phase4_screen --help
    python -m elasticmamba.phase4_native_learning --help
    python -m elasticmamba.phase4_width_timing --help

## Phase 5 独立机制研究

Phase 5 分别测试原生 B/C 状态学习与未来功能压缩。阅读 [协议](research/phase5/PROTOCOL.md)、[论文分流](research/phase5/PAPER_BRANCH_DECISION.md) 和 [研究决策](research/phase5/NEXT_RESEARCH_PLAN.md)。参考实验使用隔离的 Python 3.9、PyTorch 2.8、tokenizers 0.21.4、NumPy 1.26 和可选 PyArrow 19。GPU 资源账本及合格范围见 [资源报告](research/phase5/RESOURCE_PARETO.md)。

    python -m elasticmamba.phase5_reference_checks
    python -m elasticmamba.phase5_native --help
    python -m elasticmamba.phase5_future --help
    python -m elasticmamba.phase5_confirmation --help
    python -m elasticmamba.phase5_report --help

## Phase 6 反事实记忆与未知查询

[Phase 6](research/phase6/) 独立检验同数据反事实 KD、同一缓存上的未来查询功能方向与连续查询控制。运行入口为 `elasticmamba.phase6_counterfactual`、`elasticmamba.phase6_functional`、`elasticmamba.phase6_sequential` 和 `elasticmamba.phase6_cuda_gate`。 [冻结协议](research/phase6/PROTOCOL.md) · [决策](research/phase6/NEXT_RESEARCH_PLAN.md)

## Phase 7 科研门槛与状态压缩

[Phase 7](research/phase7/) 给出查询条件一次性压缩、直接与渐进原生 B/C 恢复及功能子空间证据。入口为 `elasticmamba.phase7_query`、`elasticmamba.phase7_native`、`elasticmamba.phase7_native_language`、`elasticmamba.phase7_geometry` 和 `elasticmamba.phase7_summary`。所需冻结基、书目、复现范围与四层研究门槛见[协议](research/phase7/PROTOCOL.md)及[来源账本](research/phase7/SOURCE_LEDGER.json)。本阶段的论文与部署决定见[阶段判断](research/phase7/PAPER_BRANCH_DECISION.md)。

    python -m elasticmamba.phase7_summary --public research/phase7 --output phase7-summary.json

## Phase 8 跨域原生状态学习与查询机制

[Phase 8](research/phase8/) 比较同预算直接原生恢复、自然段落训练与状态参数范围，并控制同一批事实的表格、叙述和查询。原生训练和独立迁移使用 `elasticmamba.phase8_prepare`、`elasticmamba.phase8_native`、`elasticmamba.phase8_native_transfer` 与 `elasticmamba.phase8_context_control`。机制和压缩使用 `elasticmamba.phase8_geometry`、`elasticmamba.phase8_external` 与 `elasticmamba.phase8_query`。[协议](research/phase8/PROTOCOL.md) · [论文与部署判断](research/phase8/PAPER_BRANCH_DECISION.md)

    python -m elasticmamba.phase8_summary --root research/phase8/records --output phase8-summary.json

## Phase 9 跨域原生状态学习

[Phase 9](research/phase9/) 使用 SQuAD 和 NewsQA 训练，在完全留出的 NaturalQuestionsShort、TriviaQA-web 上比较完整答案和开放生成。代码入口包括 phase9_data、phase9_eval、phase9_native、phase9_future、phase9_quac、phase9_cost 与 phase9_packed。冻结训练矩阵、数据版本、盲测统计和论文门槛见[协议](research/phase9/PROTOCOL.md)及[论文分流](research/phase9/PAPER_BRANCH_DECISION.md)。

    python -m elasticmamba.phase9_stats --records research/phase9/records/core --output phase9-summary.json

## Phase 10 原生低秩状态恢复

Phase 10 验证原生 State96/64 恢复、同字节非均匀秩及状态容量与记忆监督的关系。370M 原生 96 在两域完整答案排序接近同训 BASS96，且同检查点的 FP32 Packed 请求更快。适用范围、负结果及复现输入分见 [实验协议](research/phase10/PROTOCOL.md)、[资源结果](research/phase10/QUALITY_RESOURCE_PARETO.md)、[来源账本](research/phase10/SOURCE_LEDGER.json) 和 [论文初稿](research/phase10/PAPER_OUTLINE.md)。

    python -m elasticmamba.phase10_benchmark --help
    python -m elasticmamba.phase10_dialogue --help
    python -m elasticmamba.phase10_native --help
    python -m elasticmamba.phase10_allocation --help
    python -m elasticmamba.phase10_packed --help
    python -m elasticmamba.phase10_recall --help
    python -m elasticmamba.phase10_aux_eval --help
    python -m elasticmamba.phase10_prefix_efficiency --help
    python -m elasticmamba.phase10_stats --help
    python -m elasticmamba.phase10_figures --help

## Phase 11 论文确认与功能保持

[Phase 11 研究目录](research/phase11/)独立确认冻结的 370M 百万 Token State96 三臂。新 NQ/TriviaQA 各 320 个操作文档簇中，原生相对同训 BASS 的完整答案排序差为 −0.625 pp [−3.750,+2.500]、−0.938 pp [−4.062,+2.188]，两域均通过预设 −5 pp 门槛。相对适配 Full 的 TriviaQA 下界为 −5.625 pp，仍未确认非劣性；开放 EM 也不作全面等效主张。

匹配训练遗忘、State64、强训练控制及检查点绑定资源复验分别记录。Tree Training 已覆盖普通共享状态路由，相关实现保留为附录。英文完整工作稿见 [paper/main.md](paper/main.md)，实际状态与范围以 [证据矩阵](research/phase11/PAPER_EVIDENCE_MATRIX.md) 为准。复现入口见 [RUNBOOK](research/phase11/RUNBOOK.md)。本分支不合并或覆盖历史研究分支。

Phase11三轮90进程正式主矩阵通过原FP32、Graph、八文档概率与检查点绑定门禁。两个预指定b16形状相对同训BASS的Graph请求耗时降低12.03%和7.09%；活跃FP32缓存相对Full减少24.25%，同时披露较高的初始化及验证峰值。R05改善独立颜色召回，但QA及数字功能仍有取舍。来源审计及文章级敏感性不替换原冻结结果，详见[独立QA确认](research/phase11/INDEPENDENT_QA_CONFIRMATION.md)。


## Phase12 — final confirmation and bounded retention

[Phase12](research/phase12/)基于冻结Phase11提交独立维护。完成第二训练种子五个百万Token匹配臂、640篇新规范文章的13检查点评价，以及64个新增数值/资源进程。96维主要排序非劣性未在全部比较中确认；开放EM相对同训BASS的独立门槛通过，b16暖态Graph请求相对更强BASS减少10.40%/5.79%。64维通过预设次要排序门槛，相对BASS请求减少11.74%/9.81%，活跃缓存相对FP32 Full减少48.49%；开放生成和通用记忆仍有限制。

[证据矩阵](research/phase12/PAPER_EVIDENCE_MATRIX.md)、[论文准备状态](research/phase12/PAPER_READINESS.md)及[英文初稿](paper/main.md)完整报告不确定区间、候选先验、冷启动和生命周期代价。普通均衡重放改善五项校正后记忆指标，但自然QA保持未确认、教师位置为普通B的3.516倍，不认定为新算法。累计17.98个指定进程小时不等于GPU独占时间；并行阶段最低剩余显存1.43GiB低于3GiB目标，保留偏差。旧90进程计时及旧栈4.912%未达5%等历史结论不变。

[复现入口](research/phase12/RUNBOOK.md)包含冻结训练、来源排重、完整答案评价及同检查点数值/资源验证。训练和质量允许显存充足时同卡并行；正式计时要求无争用窗口。本阶段不授权push、merge、拆仓或自动启动下一阶段。

## Phase13 — 论文最终审计与低成本功能恢复

[Phase13](research/phase13/)从已核验的Phase12本地提交独立建立，完成54项冻结端点审计。主要排序6/10项通过、4项为统计不确定，没有区间证明损失超过5pp；开放EM属于同批文章上单独报告的次要统计族，不能代替排序结论。英文稿按限定任务、单环境FP32匹配训练实证研究修订，不宣称通用Full替代、新压缩算法或跨体裁/跨硬件优势。

[模型插值](research/phase13/MODEL_INTERPOLATION_RESULTS.md)通过同坐标、单模型和完整FP32门禁，但冻结的0.75比例未解决QA与记忆取舍。[低成本重放](research/phase13/EFFICIENT_REPLAY_RESULTS.md)分别核算缓存构建、教师/学生位置和实际时间，普通采样与缓存不认定为新算法。六项合成完整答案分数是四候选排序，与自然QA自由生成EM/F1分开。

[投稿准备判断](research/phase13/PAPER_SUBMISSION_READINESS.md)、[统计主张边界](research/phase13/STATISTICAL_CLAIM_BOUNDARIES.md)、[论文分流](research/phase13/PAPER_BRANCH_DECISION.md)和[复现入口](research/phase13/RUNBOOK.md)列出全部限制。主线A不依赖辅助方法成功，不继续延长确认周期。仅在research/phase13本地提交并同步获准公开树；未经批准不push、merge、投稿、拆仓或启动Phase14。
