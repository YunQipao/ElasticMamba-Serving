# 子模型数值结果

## 合成参考

FP32，3 个固定 seed × 2 个分组设置 × 4 个配置＝24 个门禁设置。每个设置由 3 个并行请求、13 个 Prefill Token、8 个 Decode Token 构成。全宽重排与原布局配对，计算、记忆、联合物理切片与稠密逻辑控制配对。四项指标均通过 allclose 和 relative L2≤2e−5。逐设置数据见 [原始 JSON](results/cpu-reference-fp32.json)。

另有 3 组可重跑测试，涵盖锚点预算及前缀不合法、空 Prefill、Conv State 缺失、dt 偏置错位、batch/配置不兼容与独立副本。此处评估输出及缓存。语言质量以独立模型实验为准。

## 正式结果门禁

CUDA Native、FP32 Graph、BF16、Mamba1 实物、Gradient/Joint/SparseSSM 校准及独立确认均待执行。既有阶段的 GPU 数值验收和负证据见 [继承清单](CODE_INHERITANCE.md)。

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
