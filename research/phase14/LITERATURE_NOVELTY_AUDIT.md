# 位置、竞争和状态降阶的查重

按 2026-12-15 可访问版本记录。论文原文用于核对机制与实验条件，代码链接只表示可核查入口。本轮跑的是库内冻结实现。没有把作者仓库的所有基准当成本项目复现。

|来源|文中检验与当前问题的交叉|可区分的实验|
|---|---|---|
|[Beyond State Capacity](https://arxiv.org/pdf/2610.19709) v1|检索失败可发生在查询前的信息传递与时间选择，容量本身不充分|需在同训 Full 上扣除原有位置效应，并直接改变保持路径|
|[Sparse Long Memory](https://aclanthology.org/2026.findings-emnlp.1944.pdf) Findings EMNLP 2026|位置曲线、长记忆稀疏性和转移瓶颈提供时间解释|固定目标距离移动竞争值，另改变读出距离|
|[Mamba Knockout](https://aclanthology.org/2025.acl-long.1143/) ACL 2025|事实回忆中的信息流切断与分层路径。另参照已存原文|破坏实验本身已有先例。纠错必须超过等能量对照并对低秩更有选择性|
|[Mechanics of Interference](https://aclanthology.org/2026.findings-acl.583.pdf) Findings ACL 2026|对 RAG 干扰进行稀疏自编码特征定位和干预|仅发现一个可恢复方向不够，需要区分同训递归状态的增量|
|[Shi 等](https://arxiv.org/pdf/2302.00093) ICML 2023、[Lost in the Middle](https://arxiv.org/pdf/2307.03172) TACL 2024|GSM-IC 的冗余语境，长文问答与键值检索中的位置和提示次序|早晚等词频、同文交换，首尾提示与假提示要一起比较|
|[On Calibration](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf) ICML 2017|验证集单温度缩放。本轮针对二候选平均 logp 的差|温度在整条答案评分后应用，严格保序。逐 token 重算分布属于另一问题|
|[Zoology](https://arxiv.org/pdf/2312.04927) ICLR 2024、[Repeat After Me](https://arxiv.org/pdf/2402.01032) ICML 2024|MQAR 和复制任务揭示信息量、记忆与检索需求|固定小词表候选重复不等于一般复制下界|
|[Feng 等](https://arxiv.org/pdf/2310.17191) ICLR 2024|上下文实体属性绑定标识、激活交换|改变键形或数值同时改变多个因素。要证明错绑还需双向交换与同键更新|
|[GHOST](https://proceedings.mlr.press/v306/menezes26a.html) ICML 2026，[作者代码](https://github.com/Menezmic21/mamba2_ghost)|输出感知分组、排序、坐标删除|继承单组模型上的 GHOST2 统计次序和物理切片，不主张首次免旋转或官方全流程|
|[BASS v2](https://arxiv.org/abs/2610.36617v2)，2026-11-08，[方法](https://arxiv.org/pdf/2610.36617)|平衡写入和读取、谱秩分配、SPAR-R 以检索探针保护层下限。以修订版名称为准|检索保护已有直接先例。未核实作者完整实现，保留 P13 的本地基、探针与适配预算，不能称官方重现|
|[CompreSSM](https://arxiv.org/pdf/2510.02823) ICLR 2026，[代码](https://github.com/camail-official/compressm)|训练时的系统降阶与影响方向保留|把谱截断加入训练环属于已有机制|
|[MOHAWK](https://arxiv.org/pdf/2408.10189) NeurIPS 2024、[交换干预蒸馏](https://aclanthology.org/2022.naacl-main.318.pdf) NAACL 2022|混合矩阵、层与输出迁移，反事实内部行为蒸馏|稀疏抽样相同矩阵项或仅匹配供体响应不能独立立项|
|[Gated Delta Networks](https://arxiv.org/pdf/2412.06464) ICLR 2025、[共享值基与自适应残差](https://arxiv.org/abs/2612.02307) 预印本|擦写与衰减耦合，已有低秩基加残差的状态压缩|跨架构需有序矩阵乘积，不能沿用每头标量衰减；新增残差必须计费|
|[DROP](https://aclanthology.org/N19-1246/) NAACL 2019|自然段落上的离散推理|本轮只派生码数补全和事实交换探针，不引用官方任务分数|

## 数学等价性检查

* 若离线目标为最大化 tr(Qᵀ(S−λN)Q)，Q 列正交，解就是对称差矩阵的前 r 个特征方向。若分母改为噪声二次型并白化，会得到广义特征值问题。两者都不能以新命名构成创新。有限窗口或目标加权也需对照[时限平衡截断](https://www.sciencedirect.com/science/article/pii/S016769111830149X)及[目标导向降阶](https://www.sciencedirect.com/science/article/pii/S0045782521005375)，这两项只按可访问摘要界定范围。
* 按历史与查询位置抽样的平方残差若期望等于加权矩阵 Frobenius 误差，只改变估计器。把难例按损失上调或优化最差位置组应首先对照 hard negative、hinge 和 [Group DRO](https://arxiv.org/pdf/1911.08731)。分差过零恒等式也没有理论首创性。
* 可辩护的空白是检验在可比初始优势下，何种**特定路径的恢复**对压缩模型比对同训 Full 更有效，且能预测未见实体和新种子。该问题本身不证明新机制。

[SinkState](https://arxiv.org/abs/2611.14246) 讨论推理时对循环状态在线做低秩分解。压缩时机、实际流量和额外分解工作都不同，不能以本试验固定子空间的活跃字节替代该方法实测。[Mamba Knockout 作者摘要](https://arxiv.org/abs/2505.24244)和本地归档正文共同核查，在线 PDF 入口有读取失败。BASS v2 未确认可运行的作者发布版本，既有适配采用 2,048 个校准词元，原文设定 4,096。P13 的六层检索保护使用独立32族的 64→32 探针，按理论字节调整总秩。没有将该对照称为全部官方基线的上界。
