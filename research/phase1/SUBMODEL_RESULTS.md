# 子模型数值结果

## 合成参考

FP32，3 个固定 seed × 2 个分组设置 × 4 个配置＝24 个门禁设置。每个设置由 3 个并行请求、13 个 Prefill Token、8 个 Decode Token 构成。全宽重排与原布局配对，计算、记忆、联合物理切片与稠密逻辑控制配对。四项指标均通过 allclose 和 relative L2≤2e−5。逐设置数据见 [原始 JSON](results/cpu-reference-fp32.json)。

另有 3 组可重跑测试，涵盖锚点预算及前缀不合法、空 Prefill、Conv State 缺失、dt 偏置错位、batch/配置不兼容与独立副本。此处评估输出及缓存。语言质量以独立模型实验为准。

## 正式结果门禁

A100 原生和 FP32 Graph 结果见下文。BF16、Mamba1 实物、SparseSSM 的 Mamba2 结构化适配及正式独立确认待验收。既有阶段的 GPU 数值验收和负证据见 [继承清单](CODE_INHERITANCE.md)。

## 官方公开权重 CPU 门禁

130M 和 370M 均为 7/7。每设定 batch2、8-token Prefill ＋ 5 步 Decode，使用固定随机 Token 和每层统一的随机前缀。比较整模型 logits 与每层两个边界的 Conv/SSM State。稠密 PyTorch 参考执行原始布局与逻辑选择，物理 NumPy 参考从 Prefill 到逐 Token Decode 复用一套缓存。全宽对照保留全部原始参数。

|模型|七档中最大 Prefill logits relative L2|最大 Decode logits relative L2|最大逐层缓存 relative L2|
|---|---:|---:|---:|
|130M|4.02e−6|1.05e−5|1.03e−5|
|370M|1.14e−5|5.40e−6|9.07e−6|

全部 allclose 成立，relative L2 上限 2e−5。130M 的 Memory87 Decode 最大绝对误差 .002884，仍满足包含相对容差的逐元素 allclose。两个权重 SHA-256 都与发布方 LFS 摘要一致。 [130M 全数据](results/mamba2-130m-cpu-fp32.json) · [370M 全数据](results/mamba2-370m-cpu-fp32.json)

单独的随机双基合成测试以非正交 write/read dual basis 检查完整变换等价性及统一子空间前缀。rank 7→4 时 Conv 缓存形状不变，SSM 缓存实际缩小。该测试尚未对 BASS 校准、模型质量或 GPU 速度给出结论。

## A100 原生 CUDA

130M batch 16 计时所用模型均通过短请求门禁。该门禁以两条短请求做数值配对，128-token Graph Decode 对比使用真实 batch 16。130M batch 1 的 Compute83 短请求，第 24 层 Prefill SSM 相对误差 2.39278e−5，超过既有阈值。Prefill 与 Decode logits 的 Top1 均一致，缓存门禁仍然拒绝，该设置未计时。其余 batch1 档位通过。 [batch 1](results/cuda-130m-b1-v4/) · [batch 16](results/cuda-130m-b16-v4/)

370M batch 1 的八个测试配置全部通过短请求与 Graph 门禁。该批次短门禁实际使用一条请求。130M 与 370M 的秩与头数分别遵守实际模型配置。源码冻结版本从 SOURCE_LOCK 对照，每次结果的运行设备及权重 SHA-256 见本轮元数据。 [370M batch 1](results/cuda-370m-b1-v4/)

## 130M 同 Head 预算的发现验证

A100 原生 Prefill，从空状态开始。校准与发现评估按书分开，同档位比较实际 Head 总量一致，Anchor 使用每层实际预算。32 个段落、每类 32 条记忆探针。表列语言 ΔNLL（nats/token）及独立实例中正确数，开发用途的描述性结果。

|候选|Head 预算|语言 ΔNLL|颜色|数字|关系|
|---|---:|---:|---:|---:|---:|
|Native Full|24|0|20/32|13/32|15/32|
|Random 三种子范围|22|+0.584 至 +2.175|13–19/32|10–13/32|10–11/32|
|Gradient|22|+0.126|10/32|12/32|10/32|
|Gradient＋Anchor|22|+0.077|9/32|10/32|8/32|
|Joint＋Anchor|22|+0.100|17/32|8/32|12/32|
|Random 三种子范围|20|+1.167 至 +4.230|6–17/32|10–11/32|10–11/32|
|Gradient|20|+0.584|12/32|9/32|10/32|
|Gradient＋Anchor|20|+0.237|11/32|11/32|8/32|
|Joint＋Anchor|20|+0.345|17/32|8/32|13/32|

Joint＋Anchor 的颜色和关系对照有改善，数字未同向。此处 .100 是四舍五入的点估计。语言上界和记忆下界的正式门槛仍待独立数据。 [全部试点与排序](results/quality-130m-v12/)

LAMBADA 从公开 test 源以冻结种子抽取 64 个候选，筛除旧实验输入。检查了 11 个旧文件，每题按最后词的整个 tokenizer span 贪心评分。Native Full 31/64，Gradient22 为 12/64，Gradient20 为 2/64。分数用于发现阶段。 [LAMBADA 原始数据](results/lambada-130m-v12/)

## 130M State 单轴及联合档

BASS 和 SPAR 保护层都用继承的固定基，在 Conv 激活后投影。全秩变换对同一原生 Full 的 logits relative L2 为 6.82e−7，allclose 通过。GHOST2 由同一组内坐标前缀生成 112/96 档。Balanced 采用新 Gradient22 Head 顺序和 GHOST2 112 坐标。

|配置|语言 ΔNLL|颜色|数字|关系|
|---|---:|---:|---:|---:|
|GHOST2 112|+0.00480|20/32|12/32|14/32|
|GHOST2 96|+0.01287|19/32|11/32|12/32|
|BASS 112|+0.00714|21/32|14/32|13/32|
|BASS 96|+0.01092|18/32|13/32|12/32|
|SPAR 保护层平均 112|+0.00768|20/32|12/32|15/32|
|Balanced GHOST2 112|+0.13343|11/32|11/32|11/32|

同一发现集 Native Full 为 20/32、13/32、15/32。GHOST2 112 与 SPAR 保护层的点估计值得独立复核。Balanced 在本小样本的语言、颜色和关系均弱于单轴 State 112。计算 Anchor 为层 23、0、22，记忆保护层为 20、19、17、12、4、5，未重合。前者来自本轮语言梯度，后者来自旧检索保护，单次重合观察不能推断层角色的跨任务稳定性。 [State 原始数据和基摘要](results/state-quality-130m-v12/)

同一次发现集的描述性重采样以书为语言单位，以配对实例为记忆单位。GHOST2 112 的语言差上界为 .0073，颜色/数字/关系差下界 0/−9.38/−15.63pp。SPAR 保护层的语言差上界为 .0136，记忆差下界 0/−9.38/0pp。Balanced 的语言差区间为 [.1023,.1606]。这些区间未做正式主检验的多重性校正，四本书与每类 32 题不足以确认联合非劣性。

另核验首轮实际 22/20-head 映射。三种 Random、Gradient、Gradient＋Anchor、Joint＋Anchor 共 6 组，各 24 层均使用同一排列。窄档每层合法前缀包含于宽档，Head 总量分别 480/528，受保护层在两档均保持 24 heads。 [逐方案嵌套验收](results/head-prefix-audit.json)
