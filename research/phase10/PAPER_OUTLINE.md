# 论文初稿结构

## 推荐合并草稿题目

*What Survives State Compression? A Matched-Training Study of Native and Rotated Selective SSMs*

### 摘要初稿

Selective state-space models can reduce inference memory by shrinking their recurrent state, but a rotated state may add computation and recovery training can favor the function used for supervision. We compare physical coordinate truncation and post-convolution rotation on pretrained Mamba2 models with matched teacher, trainable parameter counts, and supervision. On 256 held-out Natural Questions and TriviaQA documents, the recovered 370M rank-96 model changes complete-answer ranking by +0.78 percentage points relative to the equally trained rotated model (adjusted interval [−2.34, +4.30]). The same checkpoint reduces median FP32 request latency by 7.28–12.74% against the rotated model in 27 interleaved CUDA processes and uses 24.25% less active cache than adapted Full128. At rank 64, QA ranking recovers strongly, while LAMBADA accuracy remains 10.42 percentage points below matched Full128 and held-out continuation and reconstruction retain larger likelihood gaps. These results identify an operating point for the tested QA and a function-dependent limit to recovery. Open-ended QA and general-purpose deployment need separate evidence.

### 正文

1. **研究问题与强基线。** 区分缓存容量、旋转计算、低维表示恢复。比较 GHOST2、BASS/SPAR、同预算 Full 与量化的不同生命周期。
2. **方法与不变量。** 展示单组 Mamba2 的 B/C 更新、沿用的 Head/D/Residual 形状和实际 Conv 通道。旋转对状态递推可交换，Conv/SiLU 与旋转通常不可交换。原生适配实际训练裁剪后的 B/C 行。
3. **质量—状态容量。** 绘制 128/112/96/64 支持点，并以不同标记区分未训练、两种预算以及未运行的检查点。主图放自然同文干扰结果，独立语言与 LAMBADA 放另一轴，避免训练质量被 QA 平均掩盖。
4. **匹配训练与硬件。** 显示相同数据、训练参数范围、教师成本的原生与 BASS。报告 FP32 分层门禁、缓存和权重；在共同横轴上展示独立进程的速度范围。所有失配和未通过的项留空并解释。
5. **记忆功能。** 对同一文档分叉评分，用 QA、重建和联合监督构造与适配 Full 的差分；同文事实置换和多轮历史用于检验信息利用。子任务收益与容量交互分开呈现。
6. **限制与失败。** 样本功效、两尺度、短预算、当前 CUDA Tile、保护层负对照、历史失败、暂停和活跃量化差异。
7. **复现附录。** 冻结清单、数据引用、选择算法、逐层秩、训练预算、统计、硬件和脱敏配对证据。

### 方法段核心推导

单头的状态为 `H_t = a_t H_(t−1) + u_t b_tᵀ`，读出为 `H_t c_t + D x_t`。同头同一时刻的 `a_t` 在状态轴共享。给定正交列基 `Q`，则 `H_t Q = a_t H_(t−1) Q + u_t (Qᵀ b_t)ᵀ`。因此在线旋转路径可以在写入和读出之间保持真实的低秩缓存，输出只保留 `H_t Q Qᵀ c_t`。权重对应的原始方向往往在 Conv/SiLU 后才得到，普通稠密 `Q` 无法等价移到卷积或非线性之前。

当 `Q` 为坐标选择时，逐通道 Conv 和 SiLU 可以随 B/C 一起物理切片，Head、D 和其余内宽保留。原生恢复更新被保留的 B/C 行及 Conv，直接训练紧凑表示。稠密对照使用同样数量的可训练行、相同教师与计划，保留在线旋转。两种实现的存储和数值门禁均由实际缓存张量验证。

### 正文图表

| 图表 | 主图内容 | 对照与附注 |
|---|---|---|
| 图 1 | 物理原生与旋转路径，标注 Conv、递推、读出所用的各层秩 | 同组标量递推和 Conv/SiLU 不可交换，原生恢复改变的是训练后函数 |
| 图 2 | 128/112/96/64 物理字节对 QA 和 LAMBADA 的曲线 | 区分原始 Full、各秩的同预算适配 Full、同训 BASS、固定 GHOST2 及未训练坐标 |
| 图 3 | 同检查点在三个 batch 下的请求时间、实际缓存和区间 | 报告 TTFT 与 TPOT。b32 TTFT 保留 BASS 较快的反例 |
| 图 4 | 同文档 QA、续写与重建的配对 NLL 差 | 公共训练配方的功能差距和短预算 Q/R 差分分别展示 |
| 表 1 | 答案候选、开放 EM/F1、文章移除和反事实 | 两域最弱点、旧语料诊断与新盲评单列 |

主文使用一篇合并的实证稿。原生效率是证据最清楚的结果，记忆功能分化说明适用范围。训练目标和物理裁剪的近期先例放在研究问题前，避免贡献被误解为全新压缩算法。

![370M 的状态容量、记忆质量和请求成本](figures/recovery-and-cost.png)

左、中面板采用 262k 级训练结果，128 点使用和 96 同参数的适配 Full。112 使用第二种子，不同秩保持各自匹配的参数预算。右面板只展示同一 1M 检查点的 27 个独立进程。误差条为各 batch 三个进程中位数的范围，质量配对区间另见 [恢复结果](LOW_RANK_NATIVE_RECOVERY.md)。
