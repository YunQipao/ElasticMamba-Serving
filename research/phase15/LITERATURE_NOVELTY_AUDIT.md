# 绑定、竞争读取与压缩的新颖性复核

检索截止 2026-12-16。检索轴包括 entity binding / rebinding、binding capacity recurrent language models、associative recall interference、selective loss under compression、query-aware retrieval、linear attention memory update、function-preserving compression 和 relation-preserving distillation。下列状态限于可查版本。仓库链接表示核过公开入口或实现，只有明确写出运行的项目进入本轮实测。未找到代码不等于没有代码。

## 最容易重复的结论

* **A 已研究。** [Feng 与 Steinhardt，ICLR 2024](https://arxiv.org/pdf/2310.17191) 在 LLaMA、Pythia 等模型中交换表征，检验实体与属性共享的绑定标识。[作者代码](https://github.com/jiahai-feng/binding-iclr)可用。[EMNLP 2024 的表征研究](https://aclanthology.org/2024.emnlp-main.967/)也涉及绑定表征。交换答案、发现绑定方向或分解叠加特征都不足以主张首创。
* [动态重绑定，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1238.pdf)与[作者实现](https://github.com/sori424/dynamicET)用因果干预定位更新后按查询检索的注意力头回路，不同模型家族表征不同。[ICML 2026 状态更新跟踪](https://proceedings.mlr.press/v306/tang26ah.html)也约束更新类主张。本轮 T5 保留旧值和新值，不从一次更新题推断存在同构回路。
* [In-Context Binding Capacity，预印本 v1](https://arxiv.org/pdf/2609.30634)分开操纵绑定负载和干扰长度，指出单项召回变差就可移动阈值容量。一个固定记录数的命中率差不能定义独立的容量上限。
* **B 相邻机制已知。** [Mamba Knockout，ACL 2025](https://aclanthology.org/2025.acl-long.1143/)从隐式注意力及特征通路阻断事实传递，[代码](https://github.com/nirendy/mamba-knockout)。[Sparse Long Memory，Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1944.pdf)用位置曲线和通道干预区分短时近期记忆、稀疏长期通道和过渡瓶颈，[MambaInterp](https://github.com/mcairlangga2/MambaInterp)已含绑定任务。[Beyond State Capacity，预印本](https://arxiv.org/pdf/2610.19709)在提前给查询时发现相关性到达重要选择门的时机问题。已有这些解释时，不能凭低秩模型错得多断言存储不足。
* **C 直接撞车风险高。** [Binding Breaks First / BindProbe](https://openreview.net/forum?id=IhsolEaSIb)的[公开摘要与评审页](https://acceptodds.com/papers/iclr2027-58174)已经区分条目不可访问和条目可访问但配对出错，操纵缓存压缩和上下文位置。ICLR 2027 在审记录，原 PDF 访问触发浏览器验证，仅采用公开摘要及评审描述，未核实代码、全部对照或最终接收。不能主张首次发现压缩下错绑。尚未核到其在匹配恢复的 Mamba-2 原生与旋转状态中完成同一整套检验。缺乏检索命中不构成独创证明。

## 机制、工程和算法先例

|版本和可核入口|直接重合及需排除的解释|
|---|---|
|[Zoology，ICLR 2024](https://arxiv.org/pdf/2312.04927)|多查询关联召回已有可控键值任务。四查询的历史×实体交互抵消可加偏置，本身是标准双差。|
|[Gated Delta Networks，ICLR 2025](https://arxiv.org/pdf/2412.06464)及[项目代码](https://github.com/NVlabs/GatedDeltaNet)|遗忘门配合预测误差更新。实测用[公开的第三方预训练权重](https://huggingface.co/puigde/gated-deltanet-360M-15B-slimpajama)，独立复算 [FLA 层](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py)和[显式递推](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py)，没有重训作者模型。|
|[How Linear Attention Remembers，预印本](https://arxiv.org/pdf/2609.33093)|多个事实可选择性读取，局部读写路径集中，因果编辑却存在跨事实耦合。负载与间隔分开是已有设计。|
|[Interference-Aware DeltaNet，预印本](https://arxiv.org/pdf/2611.34985)|非正交旧键会接收新键纠错信号。把误差评估键与写入方向分开、约束旧键干扰已有直接设计。|
|[共享值基与自适应残差，预印本](https://arxiv.org/pdf/2612.02307)|已有共享低秩基、逐请求残差、谱截断和量化。其状态更新与固定秩 Mamba 不同。|
|[GHOST，ICML 2026](https://proceedings.mlr.press/v306/menezes26a.html)及[实现](https://github.com/Menezmic21/mamba2_ghost)|校准分组坐标贡献再物理截断。本轮继承 GHOST2 统计次序，另列谱坐标近似。均不宣称官方全流程重现。|
|[BASS v2，2026-11-08 预印本](https://arxiv.org/abs/2610.36617v2)与[正文表格](https://arxiv.org/pdf/2610.36617)|标量转移下平衡读写，SPAR 用 Hankel 谱分配层秩，SPAR-R 加入独立检索样本保护层。未核到可完整复现 v2 的作者仓库。这里运行继承的 BASS 固定基与同训 BASS，不冒称 SPAR-R。|
|[KVzip，预印本版本](https://arxiv.org/pdf/2505.23416)、[Behavior-Preserving KV Cache Compression，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2010/)、[Pitfalls，ACL 2026](https://aclanthology.org/2026.acl-long.1926/)|重建上下文、估计驱逐后输出 KL、观察多指令的选择性退化，都表明功能保留优于单看能量这一论点已有先例。|

## 算法等价检查

**D** 检索层保护、预测响应约束、旧键泄漏惩罚均有先例。没有核实到把同一四问反事实量、固定状态字节及无在线查询的 Mamba-2 投影完全结合的已发表实现。不能从这一点推出方案可行。

**E** 若最大化投影后的类间散度并约束类内散度，仍是 [Fisher 判别降维](https://pubmed.ncbi.nlm.nih.gov/24808587/)类广义特征问题。若只保留输出差、距离或夹角，须先击败[关系蒸馏，CVPR 2019](https://arxiv.org/pdf/1904.05068)。以正负匹配样本作表征对比亦有[CRD，ICLR 2020](https://arxiv.org/pdf/1910.10699)及[实现](https://github.com/HobbitLong/RepDistiller)。即使在单组、冻结输入且每头标量转移时，正交投影使内积变为 BᵀPPᵀC，也不能推出完整多层回答的收益。差异必须落在跨绑定选择性的外部预测、能量匹配后的可复现恢复、等资源强基线外的增量上。本轮不主张独有压缩算法。
