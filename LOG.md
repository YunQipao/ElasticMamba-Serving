# 项目实验日志

[Phase 1 原始日志](research/phase1/LOG.md) 记录基础实现、失败及发布来源。

## Phase 2

- 从 Phase 1 提交 `8da6b5837c69c972f14399e9a6eb55306747acb5` 起步。权重、旧项目状态映射和旧训练结果只读。新实验采用内容寻址源码归档、项目级缓存、GPU 锁和独立结果目录。
- 按 Phase 1 配对方差设定配对文档/记忆族大小，先固定协议、旧 GHOST2 坐标、BASS 基和 SPAR 保护层，再运行独立确认。112 为主确认，96/64 为筛查。
- 130M BASS112 与 SPAR112 的语言和三类记忆均通过主质量门槛。GHOST2-112 的缓存数值正确性通过，三个记忆置信下界未过线。较低秩的主要失败集中在记忆域。
- 370M 三种评分与三种预算完成嵌套和 Packed 发现筛查。按预先写入协议的速度和质量规则选择单个训练候选，其余档位保留为结构和跑分参照。
- 首次紧凑状态容量试跑使用固定 256 MiB recurrent 预算，将模型、Conv、SSM、投影基分别计账。正式比较以同一确认模型、独立 GPU 进程重新验证后为准。
- 正式 b1 第一轮在实际会话运行后，有限性检查误传 CausalLMOutput 容器，四个进程非零退出。原失败保留。修正为检查 `logits` 张量，在新冻结 checkout 重跑受影响的四个第一轮单元。其余轮次没有经过此容量检查分支。
- 370M BASS112 复用历史固定基，在同一封存数据上得到跨检查点质量通过；BASS96 仍未通过。130M/370M 两轴 Anchor 使用相同校准和逐层干预，按发现数据拆半。记忆排名稳定性不足，按照协议不启动双轴候选搜索。
- 正式紧凑路径完整重跑质量库。BASS112、SPAR112 相对首轮 Prefill 的语言界变化均小于 2×10⁻⁷，三类召回置信下界一致，按固定权重和秩配置接入独立进程计时。
- 370M JointAnchor-29 以较优发现质量和 b16 的实际 Packed 形状筛查入选。三种百万 Token 恢复配方完成及独立终点评估。两阶段能回收大部分颜色损失，但三域同时门槛及语言门槛仍未通过。保留同结构未训练与同预算 Full 控制，停止扩到 400 万。
- A100 完成 12 个配置单元的独立交错计时。两个长数值门禁失败轮次保留并排除。BASS112/SPAR112 真实 recurrent 缓存均小 12.06%，256 MiB 池中的实际会话和可运行 batch 从 13 到 15。较最快 Full 的 Graph 请求在三种形状均更慢。复测按 allocator 真实 Graph 私有池归属计费，保留总 reserved 净差及活跃临时开销。
- Full、BASS112、SPAR112 共驻一份基座的路由门禁通过，权重和投影基占用比三份独立权重少 66.55%。同时保留了额外 Packed Full 热档的成本和 eager 路由对照。
- Quamba2 独立环境中修复 SM80 编译识别、cuBLAS 静态连接、PyArrow/NumPy ABI，实际运行官方 W4A16 模型。质量上界不合格，正式同质量速度比较未触发。
- 从第一项独占 GPU 作业启动至最后一项 Quamba2 GPU 探针完成共约 2 小时 18 分，含冷编译、切换、等待及数值检查。设备空闲后收集阶段证据。

## Phase 3

- 基于 `a2bdfd6ef283ad89ca6169fb20e9e69d135f44a6`，核验 Phase 1/2 私有证据，并只读审阅 State Debt 到 `ce955a3`。沿用原始秩、投影基、权重、FP32 阈值与独立实验环境。
- 先冻结样本、SLO 与基本比较，再运行完整秩旋转、物理均匀/非均匀压缩、GHOST 诊断、合并投影与 370M 执行。使用只读内容寻址实验源码和项目 GPU 锁。
- 130M 同缓存预算下从 batch 13 到 15，原 BASS/SPAR 实际 Decode 吞吐均低于 Packed Full。连续批处理初轮的低负载 Goodput 接近，高负载和突发下 Full 占优。共享混合布局保留真实权重、Graph 池和排队账本。
- 记录 130M 原生 Full 状态的锁页 CPU 相同轨迹恢复，以及 INT8 近似恢复的数值差。回放分别纳入实际驻留和暂停控制。
- 130M 新长距质量运行约 19 分钟，包括非均匀秩和提示形状的冷启动。SPAR112 三个远端点通过，近距数字同时下界约 −5.08 pp。BASS112 有数字和关系端点未过线。
- 370M 新长距 BASS112 六项通过，预设远距关系下界为 −0.78 pp。前一阶段同名子组与本阶段使用不同事实模板，分别留存。冻结基没有因结果重选。
- 补充官方 LAMBADA 新故事与锁页暂停对照。INT8 单次恢复的数值不等价，在同一批新记忆族六端点通过召回门槛，范围限暂停时单次存取。
- 在原独立量化环境成功加载官方 Quamba2 W8A8/W4A8，实际完成 Prefill/Decode，并按原质量门槛复算。两档的语言上界超阈，停止正式同质量计时。
- SPAR 的 13 个满秩层保留原坐标并复用 Packed 执行，其余层使用原秩和合并投影。对变换后的缓存逐层验收通过。b15 固定形状纯 Decode 相对同缓存 Full b13 小幅增加约 1.6%，继续按原 SLO 审查实际回放。
- 应用级 Nsight 首次 7 分 28 秒无 CUDA 上下文或 kernel 计数，后续应用附着已结束并保留退出和原始日志。独立最小 CUDA kernel 的 90 秒探针也未得到计数。HBM/L2 计数 BLOCKED。
- 全部项目 GPU worker 完成，从首次 profiling 到最后诊断约 1 小时 11 分。保留 original/合并投影/满秩层复用的实际数据，不扩大模型、路由或生产服务研究。

## Phase 4

- 起点为 `1b6c0768ac4401d5c6752fbb74ab164c1dae3e87`。继承 Phase 1–3 数值门槛、Packed Full、固定校准基、LAMBADA 排除记录和 INT8 暂停对照。GPU 改用本阶段的内容寻址冻结归档，所有旧项目只读。
- 初次数据加载遇到 Gutenberg 67098 重复 START。在未生成任何模型输出前修复边界解析，冻结新源文件。随后保留 GNU timeout 复合时长不受支持的启动失败，改用固定秒数重启同一归档。
- 130M 分组满秩和残差坐标置换通过数值门禁。普通 FP32 离线权重乘法构造的 PCA 全宽超相对 L2，离线 FP64 修正后，FP32 推理通过绑定与解绑定路径门禁。错误对角末层保留为负对照。
- 三种 262,144 Token 原生 State112 配方完成。只更新 B/C 的简单 KD 在发现集的最差记忆端点最好。附加 B/C 功能 MSE 没有超越简单 KD。LoRA 合并模型的实现门禁失败，保留全部原始量测。
- 固定新确认库以无共享作者的 64 篇 Gutenberg 英语文本和每域 512 个事实族评估。32-token 角色隔离审计通过。第一次 CPU 审计误导入 GPU 模块导致无活跃 Triton 驱动，重新隔离为 CPU-only 后通过。
- 真共享分块基的 128/112/96/64 四档参数和投影基 storage 指针一致。Triton 融合路径通过秩特定门禁，并补齐满秩 Graph/Eager。三档总时延收益仍受模型投影和状态更新桶约束。
- 逐项完整冻结 A 的两个候选及三个对照。未来校准在 96 的同组同秩对照上独立改善四个记忆端点，两个新方案仍无法满足相对 Native Full 的所有质量门槛。
- 原生 112 的 B/C KD 通过 Prefill、Decode、Conv/SSM 及 Graph/Eager。相同检查点使用 PackedMixer，b16 发现性请求缩短 6.48%，b1 增加 2.85%。独立质量六项的最差下界为 −6.64 pp，保留为受限候选。
- 锁队列先选中多档 worker，依赖结果仍不可读，第一次 worker 正常退出且未生成端点。使用同一归档并在持锁前等待依赖完成，复跑成功。128 覆盖在 256 族机制诊断中通过，直接共享切到 96 的下界更低。112 成功触发百万预测 Token 预算。
- 112 百万预算到达 1,048,576 预测位置，合并与物理门禁通过。发现库最差点差从 −7.5 pp 到 −2.5 pp，四项端点改善。为终点保留独立书目和未见模板。第一轮隔离审计误将历史书目归档指为已解包目录，发现文件缺失即退出，未加载 GPU 模型；从已核验旧归档恢复输入并用相同冻结源码复跑。
- 同等 Packed 宽度对照全部通过实现门禁。Magnitude704 与 GradientAnchor20 的 b16 发现请求为 298.23 和 277.06 ms，两档在 b1 均慢于 Full，独立质量门槛也未达到。
- 预留确认库隔离审计通过，32 篇新书目与每域 512 个新事实族全部实际运行。百万 Token 模型独立语言 ΔNLL −0.01682，近关系相对未训练有正下界，通用六项最差下界 −7.23 pp。三条路线均有初步实测，当前没有新档位通过全部质量和资源门槛。
- 从首个独占 GPU worker 到末次独立确认结束，墙钟约 54 分钟，包含启动失败、锁等待、冷编译、复验及相邻诊断。正式部署性能、BF16、Nsight 硬件计数和 370M 扩展维持其各自门禁。

## Phase 5

- 从 `e36413245cb914cb9b726e7e513eea3f538f41dc` 起步。核对 Phase 1–4 和 State Debt，继承 GHOST2、BASS、SPAR 映射与旧 CUDA 资源门槛。100 的直连和经备用节点的 SSH 连通测试超时后，在 Mac 的隔离 Python 环境使用同一原始模型。参考结果不具有 CUDA 计时或缓存验收资格。
- 本地参考的 chunk 递推与状态删除公式经过独立 FP64 数学验证。13 条历史实际 CUDA 样本的候选命中一致。CPU 参考的满秩旋转、因果填充及原生 96/112 物理行切片另行核查。旧模型、历史结果与旧资源始终只读。
- 首次发现书目 1049 正文格式无法由冻结解析器通过，在任何模型发现输出之前按预设作者排除从预留库补入。已完成的无训练 Full 结果与 Full 教师模型在大小写不敏感文件系统发生同名覆盖，使用匹配批次的 LoRA 进程对照恢复独立 Full；将两个自然语言文件更名为明确不同的标签保留。后续代码在源头采用不同标签。
- 最初查询加权训练在动态批次形成内存压力。完成训练循环后在启动评估前终止该进程，保留训练曲线。固定右填充、有效位置掩码和分配上限后复跑普通混合、查询加权及 Full 适配，合并和数值检查通过。
- TOP2 完成 Block32 96/112 同秩筛查、同额外 Token 纯语言控制、288 次实际状态删除、未知模板迁移和 96 的正确/错误目标梯度对照。累计传播与事实匹配未超过查询尾。实际答案梯度解释排序很强，但汇聚成固定子空间后未超过错答对照和现有强基线。
- 新模板压力测试的 Full 有端点接近机会。尚未启动原生确认时，限定其规模与未来压缩一致，并冻结另外的 128 族能力控制。两个库均保留。能力对照沿用已知可胜任的模板格式与新事实、种子和 ID。独立真实文档无已知角色的连续 32-token 重叠。
- 能力控制的 Full 六项均高于机会，12 个窄端点变体没有通过全部通用门槛。历史 26 万和百万在同一库的最差记忆下界为 −14.06 和 −12.50 pp。真实目标固定基对照未通过，按冻结规则结束该支路。
- 新模板及真实上下文检测经实际执行后，普通混合和查询加权在条件第二问分别为 218/576 和 213/576。两者 SQuAD 派生均为 38/96，新的 LAMBADA 均为 62/128。能力控制仍无新通用合格档，因此停止 262k 新配方、96/64 原生扩展、370M、联合嵌套和正式服务性能。
- 本机模型作业从 14:49 至 15:53，约 64 分钟墙钟，包含内存压力恢复、排队和全部对照。在独立的冻结源码目录运行，本地私有归档含成功和失败、训练日志、适配权重及原始公开语料镜像。README 和公开结果只收录可审核的指标、来源和可复验代码。

## Phase 6

- 以 Phase 5 `f5017f4fa4bcab3572dda1cb59e2056d80641046` 单独开展。100 已恢复，先同步并双端校验 Phase 5 冻结树、bundle 与私有证据。保留 Mac 初始运行和第二种子停止处，A100 提供完整同 backend 两种子。
- 冻结 96 族反事实确认、匹配训练预算及单一双差损失。教师误差下降 0.204 logit，但正确率增量为 0。未触发 262k 或进一步状态压缩。29 条去重真实 QA 与 48 族二次读取仅作范围明确的辅助检查。
- 实际克隆同一 SSM/Conv 缓存，12 个主事实族及 24 个新模板事实族在三层执行 4320 次等秩删除。保留前缀、已知问题及 Oracle 作用范围。联合有效秩略增，最强前缀新候选未超过简单离线联合对照，停止新固定基。
- 连续查询的首个 48 族压力组 Full 能力未过。冻结 96 族能力对照后，Full 正确比错误首答高 20.83 pp。压缩相关交互无独立信号。
- A100 原生 Full 与 GHOST112 的 FP32 Prefill、Decode 及缓存均通过，实配原生缓存缩小 12.12%。所有当前训练候选未过通用质量门槛，未进入正式 Packed、Graph 或系统时延验收。只在 Phase 6 独立分支交付。
- 二次读取发布审计发现第一个答案可能与编辑后第二答案重合。从科学汇总排除初次对照，保留失败原始记录。在独立种子上断言两个分支的目标均未被第一答直接泄漏后完成复跑。
- A100 冻结 worker 的独占墙钟合计约 4 分 46 秒。保留失败与复验在双端私有归档中，公开树仅包含聚合、逐例分数、来源与实验代码。

## Phase 7

- 以 Phase 6 冻结提交创建独立研究分支。先核验父版服务器交付及两侧实际模型、分词器和三项校准资产的 SHA256。实验都用各自的只读源码树。首次 GPU 恢复作业检测到在用后退出，相同冻结配方等到空闲再运行。
- 物理实现并测试 Full Prefill 后一次性低秩边界与从空状态的预构建档。130M 预测答案梯度两个秩都未超过固定 GHOST。370M 的 112 梯度与可见问题能量前向同为 20/36。公开保留按事实族配对的候选、错误分层和成本。
- A100 完成 130M 三组 1M 和 370M 三组 262k 同预算恢复。130M 渐进相对直接仅 +0.52 pp，370M 为 0.00 pp。保存未训练以及同预算适配 Full 控制。原生 112 的已知模板恢复与真实上下文迁移分开判。
- 几何第一轮的填充及自然样本筛选失败均保留。新 token 正确性与自然输入排除通过。32 段落独立复验显示，两个模型的问法与事实 Top-2 重叠差方向都与合成任务相反。保留实际单次删除、符号和联合秩。
- 记录单独的真实文本 LAMBADA、六本文档语言 NLL、未见事实模板、精确检查点原资源和历史门禁。所有失败、训练权重和机器输出均进入两侧私有证据。
- 四份 Native/Packed 检查点在两形状通过原 FP32 门禁。130M 直接模型与 Packed Full 的八个 Graph 对 Eager 通过。实测缓存减小 12.12%，b16 两个独立进程 Graph 差值 −1.30% 与 −6.19%，Eager 稍慢。真实任务缺口限制结论。独占 CUDA 作业墙钟合计约 47 分钟，含加载、评分与门禁。

## Phase 8

- 基于冻结 Phase 7 提交建立独立 Phase 8 分支。100 恢复后，Phase 7 checkout、bundle、逐文件清单及两份私有证据归档通过原 SHA256。Mac 归档先校验已有前缀再续传到新目录。
- 使用 SQuAD 源文件文章分层、历史题号和段落排除，以及去历史故事的 LAMBADA。首次数据准备的可用段落不足，先冻结修订样本量再开始比较。首次评分的词元列表拼接错误保留，并使用新冻结源码重跑。严格 QuAC 单词元筛查只得到一个段落，原失败保留，单独复验首词元任务。
- 两个规模完成内容匹配的表格与叙述、答案符号控制、相同删除方向及问句外壳复验。方向重叠的格式影响跨规模存在，排序反转和对实际删除影响的解释未能稳健复现。
- 370M 新库 204 个事实族使用同一边界的均匀 BASS、GHOST 校准适配、查询尾和模式能量。查询尾相对最强固定对照的增量 +1.47 pp，额外探针和构基约 102 ms，结束该算法支线。
- Mac 参考实现用于机制、容量及训练稳定性；A100 上在冻结源码树完成同预算原生恢复和参数范围消融。保留模型、源文件哈希、逐例数值和失败记录。Phase 8 完整私有 Mac 归档的跨机传输未获审批，原始数据、检查点和日志留在其各自执行端。
- 原生主队列在约 1 小时 53 分钟内完成。130M 的两种子各有 262k 与 1M，370M 的两种子各有 262k。两尺度在 SQuAD 派生题均超过同预算普通 KD 和固定 BASS112。独立 QuAC 首词元对照没有稳定的同秩优势，LAMBADA 增量未复现。
- 两个实际受评分的 D 检查点通过旧 FP32 Native/Packed 门禁。130M 同一 SHA 的新 GPU 诊断显示真实 Packed 缓存减少 12.12%，b16 Graph 两轮较快。质量门槛的限制使该时延不能作为通用压缩的同期 Pareto 结论。

## Phase 9

- 以 Phase 8 精确提交创立独立本地研究分支。复验 Phase 8 服务器冻结交付包的 SHA256。在执行端原位使用获准的 Phase 8 语言银行和检查点，保留上阶段完整归档的审批范围。
- 从指定公开发布源构造 SQuAD 与 NewsQA 训练、同源文章验证、NaturalQuestionsShort 与 TriviaQA-web 盲测。370M 原 Full 完整排名为 128/128、124/128。适配模型评分前冻结独立文档的同文候选补组，保留原主端点。
- 真实 130M 与 370M 检查点的共享前缀验证保留分叉状态与梯度。CPU 实测均过原本容差，detach 与误续另一分支能够检出。首轮将新目标梯度增量误用等价性阈值的失败保留，分别验证闭式新梯度与实际模型量级。
- 370M 小步 GPU 预检确认原生、BASS、两种共享前缀目标可更新，适配 Full 与同参数 BASS 的重排初始化通过 FP32 核对。正式统计仅用预指定预算输出。
- 26 个主训练臂全部完成。370M 两种子同文干扰题中，单源 B 相对 A 提高 15.89 pp，多源 C 提高 15.10 pp。C 对 B 为 −0.78 pp，对同训练 BASS112 为 0.00 pp。主排名同样未确认多来源或原生布局优势。
- 参与真实历史的 QuAC、同历史三功能盲测、QA/续写/重建三类移除、未训练 96/64 及同检查点资源测量全部办结。稳健目标在两个盲源都使重建 NLL 变高。按冻结门槛停止 96/64 进一步训练及预算扩张。
- 130M 适配 Full 的参考 b4 解码最大绝对差越界，保留数值并留空计时。370M b16 Packed 适配 Full 首次段错误，唯一一次同权重和设置复跑成功，记录两次状态。原生 112 同实际权重的 Packed 缓存降低约 12.12%，时延变化依形状而异。
- 四个完整作业的源、输入及结果清单逐项核验。Mac 与 100 对 155 份数值与阶段状态文件逐文件比对通过。执行端保留全部检查点及机器日志，交付候选的范围限于代码、报告、来源信息和脱敏结果。

## Phase 10

- 基于 Phase 9 提交 `d6f947d78e3beac74668bc81a8e4e5b1bb146406` 建立独立本地工作树。按相同训练计划执行 96/64 恢复、真实同字节非均匀秩、同 96 参数范围的容量—功能消融。暂停态量化单独计量。 [Phase 10 协议](research/phase10/PROTOCOL.md)
- 首次冻结训练的 fixture 校验误用了 gzip 文件哈希。旧启动在加载权重之前停止，复验未压缩文件哈希后使用新目录。校准前检查有 61 个符合长度的开发窗口，两份下游排队执行在取得 GPU 前取消，并重新冻结为 60 个窗口。Phase 9 历史记录保留。
- 独立复编两份盲测 fixture 的字节和 SHA-256 完全一致。CoQA 使用与作者发布记录一致的文件，弃用校验不匹配的镜像副本。无 Phase 8 完整私有归档传输。 [来源账本](research/phase10/SOURCE_LEDGER.json)
- 核心 96 三臂 27 个独立进程完成后，GPU 出现第二项作业。b16 静态 64/保护/逆序/随机记录了显存不足，b32 部分旧计时不可确认独占。暂停本轮并终止本轮当前计时子进程，检测连续空闲后恢复。另开冻结目录复跑受影响静态布局，并补同预算保护组/均匀组。原退出记录、门禁和已验证的核心结果分存。
- 重复 GPU 争用期间使用低优先级 CPU。130M 首个完整开放生成参考在 18 分钟处超时，停止本轮该队列，原始退出码保留。另开 256 文档完整答案 CPU 排序，仅测正确文章/无文章；开放生成及历史指标由已完成的 370M 主试验和后续可运行的 GPU 核验保留。并行的 370M 同文档 CPU 功能诊断使用已训练的 B 检查点，独立于 Q/R/J 因子对照。
- GPU 持续被独立作业占用时，130M Q 和 R 的匹配监督对照在低优先级 CPU 进行短预算筛查并安排 262k 代表臂。96 和 Full 都只更新 96 个 B/C 状态坐标对应的行，保持任务数据槽位、总预测位置及教师计算。CPU 证据用于质量和功能诊断，CUDA 资源不由该结果替代。
- CPU 262k 对照的两个并行 Q 首次启动收到本地库信号 11，R 路径继续。新冻结目录仅错开重试 Q，也只在对应 R 检查点确实缺失时补跑。首次 CPU 新事实召回也收到信号 11，保留失败记录后以一致的线程数和较小 batch 单独复跑相同独立事实条件。GPU 上的原方案和数值门槛均保留。
- 进一步核对发现 CPU 容器只配置了 10 核的持续配额。停止本阶段两个并行的长预算 CPU 尝试，缩减为每进程 4 线程的短对照与推理，未动其他作业。130M 的四臂短监督配对已完成，并保留无法使用长预算 CPU 调度的证据。GPU 监视器仅处理本轮子进程，连续 5 分钟确认空闲后恢复暂挂队列。
- 370M 原生 96 与同训 BASS 的 1M 答案排序差为 +0.78 pp [−2.34,+4.30]，同检查点主计时相对 BASS 快 7.28%–12.74%。64 在相同训练后大体保有排序质量，LAMBADA 相对同训 Full 仍少 20/192。 [质量与恢复报告](research/phase10/LOW_RANK_NATIVE_RECOVERY.md) · [资源账本](research/phase10/QUALITY_RESOURCE_PARETO.md)
- 独立事实族的 CPU 重试在 50 分钟到期前完整写出预训练 Full、原生 96 和同训 Full 三臂，每臂 288 族。后续 BASS 与 64 未写出完整臂，留给冻结 CUDA 确认。CoQA 纯 teacher-forced 的 CPU 参考完成四臂，保留了配对历史作用和通用记忆验收的反例。 [记忆功能结果](research/phase10/CAPACITY_FUNCTION_INTERACTION.md)
- 两尺度完成 A/Q/R/J 的 CUDA 配对验证及 CoQA 开放生成。96 联合监督后相对匹配 Full 的续写和重建缺口在两尺度都存在。问答监督的相对低秩增量跨尺度方向相反。新事实族补齐独立和连续提示的同训 BASS；原生 96 和 64 的专项 QA 结果均不能转成通用记忆结论。
- 75 个绑定质量文件与检查点的 CUDA 过程通过数值和 Graph 门禁，覆盖三档代表性物理秩、长请求和同训非均匀对照。另复跑受争用影响的固定布局。保护 64/128 和均匀 96 同训排序同为 72.27%，三个 batch 的请求时间差低于 0.5%。共享 256 历史的 16 个未来分支时，实际训练峰值和更新时间分别下降 68.65% 与 49.19%。 [计时指纹](research/phase10/receipts/quality-cost-binding.json) · [完整资源结果](research/phase10/QUALITY_RESOURCE_PARETO.md)
- 收束为一篇带明确定义适用范围的实证稿。复论文稿件与部署门槛单列，现有非均匀分配停止。归档 314 份已核对 SHA-256 的脱敏结果文件及过程回执。 [论文初稿](research/phase10/PAPER_OUTLINE.md) · [结果清单](research/phase10/receipts/final-verified-export.json)

## Phase 11

- 基于精确 Phase 10 提交 `a5146e0c0bcd846aaf54eef3c401b1668f28997f` 建立独立 `research/phase11` 工作树。核验执行端 Phase 10 冻结交付包，不传输受限的 Phase 8 完整私有归档。
- 训练、质量和数值诊断允许按实际显存同卡并行；正式性能另等无争用窗口。CPU 线程数符合已知配额，不终止外部任务。
- 评分前冻结 NQ/TriviaQA 各 320 篇独立文档，排除旧文档簇、问题和已见文本片段。四项主比较按统一校正区间验收。原生96相对同训BASS两域通过完整答案排序门槛，相对适配Full的TriviaQA仍未确认；开放答案与文章使用控制单独报告。
- 首次序列重放预检把普通步骤全补齐到288，实测成本不合适，只停止本轮自身pilot并保留部分结果。修正后所有配方共用P10并集padding，其余普通步骤保持128。真实序列、答案及教师位置分别记账。
- 两个独立显存准入检查在进程交接时竞态，剩余显存降至约1.7GiB。仅停止本轮新答案重放pilot，保留中断记录。新冻结包提高准入余量、采用更有效的匹配microbatch，并等待GHOST质量任务完成；其他科研任务不受影响。
- 复用已有独立Quamba运行时，下载官方公开370M W8A8固定revision并在Mac与执行端分别核验作者SHA256。实际加载及八步cached Decode数值有限；活跃eager SSM仍为FP16，Graph分配API的INT8形状不能替代实际Graph执行证据。验证后仅删除本次Mac中转权重。
- [冻结协议](research/phase11/PROTOCOL.md)、[来源账本](research/phase11/SOURCE_LEDGER.json)、[独立确认](research/phase11/INDEPENDENT_QA_CONFIRMATION.md)及[英文工作稿](paper/main.md)同步维护，保留未运行和阻塞条件。

- 完成33条保存的恢复轨迹，累计14,247,686个监督位置；同配方计数、计划哈希和可训练参数匹配通过。64普通及P10完成1M；64答案重放保留UNTESTED，不自动扩4M。
- 90个正式主进程全部通过原FP32、Graph、概率和资产绑定门禁。预指定b16 Graph请求相对BASS减少12.03%和7.09%，相对更快Full仅4.56%和2.99%；Full TriviaQA非劣性仍未确认。
- 元数据补审将320个NQ问题映射到315篇文章，发现7篇旧评估重叠与4篇显式SQuAD训练重叠，合并10篇。保留主结果；排除已知重叠后的305篇文章配对敏感性支持相同方向，但不替换冻结门槛。TriviaQA底层页面独立性未完全核实。
- 答案位置R05使原生96近距颜色从69.27%升至98.44%，但新的QA及数字任务显示功能取舍，教师输入成本约为普通B的7.7倍。不将不同检查点的速度与恢复质量拼接。原生64的P10近远颜色由50.00%和61.46%提高到88.54%和82.81%，仍非通用Full替代。
- 共享训练强控制中，2048/8通过严格梯度检查，shared比逐层checkpoint快59.34%，但峰值高119.93%。256/16与1024/16未通过原相对梯度门槛。Tree Training已有核心路由机制，独立算法论文NO-GO，保留实证附录。
- 固定1GiB活跃Conv及SSM预算的12进程复验通过：Native和BASS96为27槽，Full为20槽。报告模型Token吞吐，不宣称服务Goodput或整卡最大会话数。

- 旧Mamba栈首次因缺失自动调优工具模块而阻塞。新冻结包仅增加受限导入兼容，保持算术和门槛、旧环境不变；12进程全部通过。旧栈Graph收益4.912%，低于5%，不通过四舍五入提升结论。第二GPU泛化未确认。

- 最终数值快照580份逐文件SHA核对通过，519份执行端实际数值文件再次核验无变化。126个独立正式进程通过全部对应门禁（主矩阵90、GHOST2参考12、缓存预算12、兼容移植12）。记录的进程墙钟21.189至21.222小时，另列中断估计0.183小时；执行阶段跨度12.819小时。八项CPU检查通过。

## Phase12 — final confirmation and bounded functional retention (started2026-12-11)

- Create isolated `research/phase12` from `481b1566f8cd89e795f6c757be2d3aa419db4403`, preserving historical branches and read-only reference repositories. Freeze a second370M training seed and all128-B/C-row BASS/Full upper controls before new outcomes.
- Resolve original-source Wikipedia page IDs and redirects, exclude known training/evaluation articles and full prior-passage shingles. The old MRQA web source cannot supply the strict sample; switch prospectively to original single-page TriviaQA-Wikipedia evidence. Freeze320 new articles/domain and separate development by canonical-ID hash.
- Full-only development chooses the512 cap under the frozen longest-passing rule. URL-encoded titles and one blank-placeholder question require audit corrections; all ten resolved articles are absent, leaving the cohort unchanged. A new exact16/32-token comparison against the actual680k book-language stream finds zero overlapping histories.
- Preliminary OriginalFull scores expose candidate/question priors. Both initial source versions are subsequently invalidated by complete-source audits; retain their numbers only as source-failed diagnostic records, not final confirmation. A single admitted final cohort is rescored from the beginning.
- An auxiliary generator audit detects answer/load coupling. Preserve the completed biasedR0 control, interruptedBAL pilot, source/data versions and all costs. Main training and natural QA are unaffected. Freeze a corrected same-budget seed12107 R0/BAL matrix with orthogonal train/dev/confirmation fact families and no-history/unrelated-history controls. No new loss or compression-algorithm novelty is claimed for ordinary replay.
- Training/quality use pilot-based shared-memory admission; final monitoring below records a transient reserve miss. Only exact owned CPU admission queues are deferred/superseded; no external process is signalled. New resource probes wait for a quiet window and bind the same quality checkpoint/fixture SHA. Old90-process results remain historical, not rerun or pooled with the new instrumentation.
- Local Phase12 commit and approved source/aggregate delivery follow closeout; no push, merge, repository split or next phase is authorized.

- All five second-seed1M training endpoints complete with identical schedule SHA and1,057,624 supervised positions, including1,049,088 public-language positions. Selected-row controls adapt9,483,264 parameters; all-row BASS/widerFull adapt12,644,352. Changing contention prevents interpreting process-wall differences as exclusive-GPU compute matching.
- Complete historical-source exclusion expands to3,095 canonical articles. Final640-article artifact passes read-only16/32-token overlap audit across14,571 unique historical streams. Source-only repairs preserve all64 development objects and the frozen512 Full-capability choice. Both earlier source-invalid scoring runs and costs remain archived.
- Corrected two-seed local CE probes complete on the same16 independent bundles. QA alignment is mostly positive for colors/relations and mixed for numbers, with weak continuation antagonism. This is not a full CE/KD conflict diagnosis. Question-agnostic majority-answer controls reach41.80%/47.66%/49.41% on new color/number/relation tasks; the25% floor alone cannot demonstrate queried-record retrieval.
- Access interruption blocks final output collection and closeout launch. Save a local incomplete-phase checkpoint with explicit pending manuscript tables and delivery status. Do not infer remote job completion or algorithm failure; no publish/merge/next-phase action.

### Phase12 closed execution and revised paper — 2026-12-12 (Asia/Shanghai)

- Connection recovered; inspect completion before bounded closeout, restart no training. Final source-admitted13-checkpoint article outputs, six corrected replay arms, fixed development curves and64 resource processes are complete. All64 pass original numerical/checkpoint/clean-window gates;48 principal processes are independent three-round comparisons,16 are one-process screens.
- New article confirmation retains320/source,3,095 canonical article exclusions and zero16/32-token matches against14,571 historical streams. Both sources areWikipedia. Four of ten available96 primary ranking contrasts remain inconclusive; separately corrected openEM bounds versus selected/all-rowBASS pass. No primary promotion, model selection, margin change or sample extension.
- Native96 batch16 Graph reductions versus all-rowBASS96 are10.398%/5.786%, but versus fasterFull2.457%/3.912% miss the5% practical gate. State64 secondary ranking bounds pass versus matchedBASS/Full; Graph reductions versusBASS11.739%/9.807%, active cache48.491% belowFP32Full. This is scoped resident model execution, not QA-pipeline or Serving latency.
- Ordinary replay improves native complete-answer memory by7.812–21.875pp (five of six corrected intervals positive), with broaderQA retention still inconclusive. Teacher positions3.516x and calls4x ordinary680-stepB are explicitly charged; no1M/4M extension, new algorithm or second paper is claimed. Historical language diagnostics and new function suites cannot establish universal replacement.
- Designated process wall17.9808h; observed nonformal stage span8.8117h, neither exclusiveGPU busy time. Closed anonymous monitoring records1,463MiB free at minimum, below nominal3GiB in five samples. No completed owned output reportsOOM, but external-user effects are not known. Retain this resource-policy deviation; all64 timing windows independently pass. Stop the owned observer, leave no own GPU module or continuing experiment queue.
- Revise the complete English empirical draft, explicit baseline-mechanism scope, figures, failure ledger and source/quality hashes. Preserve initial access-blocked commit and invalidated cohorts as history. Final private delta evidence stays outsideGit, and approved public-tree synchronization is checksum-verified separately. Localcommit only onresearch/phase12; no push, merge, repository split, submission or Phase13.

## 2026-12-12—13 Phase13：最终主张审计、参数插值与低成本重放

基于已核验本地Phase12完整提交4edb30a8ea4d5c2ee72ee4c3e71b68daf54bfa02建立独立research/phase13；保留main与所有历史分支及原结果。主线A完成54项冻结端点和质量—资源绑定审计：主要排序6/10通过、4项INCONCLUSIVE，无区间证明损失超过5pp；开放EM为同批文章上另报的次要统计族。保留更强BASS、两种子、Wikipedia限定来源、候选先验、冷启动/生命周期、旧栈4.912%及历史显存余量偏差。未重复64进程矩阵，未新增主确认样本。英文主稿及18页作者审阅PDF、三张主要审计图和一张辅助成本图完成；投稿准备GO仅适用于限定范围的匹配训练实证论文，未经授权不实际投稿。

新辅助库含每来源32篇开发和128篇盲测规范文章，记录预选择16-token排重；训练/开发/确认分别使用独立事实键及表面模板。新合成任务采用四候选完整答案平均词元概率排序，不能当作自由生成EM或普遍记忆功能。保留初始42篇重叠候选及第二来源候选，不用任何模型结果筛选数据。

同坐标R0/BAL五比例开发后冻结alpha0.75。盲测相对R0的NQ排序差−3.125pp[−8.594,0]，五项记忆增量区间为正；相对纯BAL全部记忆点下降，远关系差−11.328pp[−18.359,−5.078]。完成单模型合并、父对象释放及全部Prefill/Decode/Conv/SSM数值门禁；停止该插值配方，不在确认集重选比例，也不借用旧检查点性能。

六条Native96/BASS96/Full128匹配臂完成固定680更新、每臂263,243监督位置。缺口定向相对均衡随机的六任务均值变化为−0.456/−0.130/−0.716pp，均未达到预设+2pp信号。每臂冷等价教师位置为462,972—463,357（普通B的1.013—1.014倍，旧重放为3.516倍），但池大小及种子改变、远关系和QA保持仍有限制，不能宣称等质量修复。385条完整FP32教师缓存通过逐条新鲜输出及负对照验收；训练共享构建117,703,607字节并单独计费。84步fresh/cold/warm三进程报告墙钟135.710/135.410/117.269秒，冷缓存仅改善0.221%，暖缓存改善13.589%；不外推为完整262k训练或推理速度定理。三案参数轨迹通过FP32门禁，冷/暖文件一致，fresh仅容差等价。

全部23个指定GPU进程正常退出，累计4.1125进程小时，执行跨度2小时30分34秒；与GPU独占时间区分。2,911份匿名采样最低空闲24,440MiB、无低于3GiB记录；不据此保证其他用户健康。33份脱敏原始数值导出、6冻结包和25项检查点引用在执行源端重验SHA，最终无自身冻结树进程。未启动1M/4M、B3/PCGrad、新64训练、在线查询或Serving。新损失/冲突第二论文NO-GO，条件诊断UNTESTED，历史BF16/Nsight/其他硬件限制保留。

本地工具修正、瞬时连接问题、失败候选和未经执行条件均写入Phase13记录；没有重启或改写已完成实验。只同步获准公开源码、配置、稿件和脱敏聚合结果，不传私有权重、Adapter、缓存张量、原始数据、机器日志或受限旧归档。仅research/phase13本地提交；不push、merge、拆仓、投稿或启动Phase14，交付后等待审核。
