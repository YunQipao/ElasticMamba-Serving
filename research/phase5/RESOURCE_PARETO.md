# 资源账本

本轮主要样本运行于 Mac Metal FP32 的独立参考实现。缓存、吞吐、TTFT、TPOT、CUDA kernel launch、Graph 池与跨档实物共享的正式对比需要重新通过已有 CUDA 数值门。Metal 机制运行时间与 A100 端到端性能口径不同。BF16 及 Nsight HBM/L2 继续 BLOCKED。保留未达质量的实验结果作为机制证据。

Phase 4 的实际 A100 FP32 对照中，原生 State112 的物理 recurrent 缓存为 17,190,912 B/会话，而 Full 为 19,562,496 B，减少 12.12%。26 万历史阶段检查点的同等 Packed 独立筛查为 batch 16 请求快 6.48%，batch 1 慢 2.85%。这些数字对应各自原模型与当时请求，Phase 5 的新检查点不引用旧速度作收益。 [历史实际资源](../phase4/RESOURCE_PARETO.md)

参考原生结构继续保留完整 Head、D、残差宽及扩展宽。原生模式不调用压缩基的在线乘法。基矩阵投影的实验仍具有输入/输出两次在线变换。按几何计算可以预测状态字节，GPU 实配与服务容量需另行测量。

| 本地短预算控制 | 预测 Token | 训练秒 | 教师秒 |
| --- | ---: | ---: | ---: |
| B/C CE | 32,768 | 25.32 | 0 |
| BASS KD | 32,768 | 33.48 | 9.03 |
| Full KD | 32,768 | 32.46 | 8.92 |
| 双教师 KD | 32,768 | 43.98 | 18.42 |

记录的是独占 Metal 参考程序的实际训练墙钟，含教师前向和优化器。具备不同长度的记忆批次先受本机内存压力影响，再以固定填充桶复验。两次运行均保留，分开解释。 [训练曲线](native_state_learning/discovery)

CPU FP32 参考模型实物权重由 Full 的 515,958,528 B 降至原生 112 的 513,583,872 B 和 96 的 511,209,216 B。固定 token 对照中原生 112/96 的候选分数与全模型坐标投影对照相等。全宽块旋转的候选分数相对 L2 为 5.01e−6，右填充负对照为 3.74e−6。该模型级探针用于验证当前离线变换与推理形状。 [实物权重与数值探针](future_functional_compression/reference/physical.json)

混合与查询加权的固定批次分别实测 80.78 s 和 93.53 s 的训练时间，其中教师 19.98 s 和 22.23 s。两者共享 24,576 语言位置、13,709 记忆位置和 128 个查询答案位置，教师调用数一致。此次墙钟差异仅来自本机实现筛查。原生合并版的权重远小于保留独立 Adapter 的拷贝方案，实际 112 与 Full 权重差约 0.46%。目前 112/96/128 仍落在已有 CUDA SSU 的同一 128 Tile。 [本地物理权重](future_functional_compression/reference/merge.json)

未来功能发现及干预合计本地实际运行 283.98 s。等新增 token 的纯语言筛查 42.24 s。目标梯度子空间试验总计 38.31 s，其中 12 条实际校准轨迹、24 次反传用 8.31 s。该费用属于离线校准，基在请求前固定；现有结果没有新延迟或服务容量优势。 [机制资源账本](future_functional_compression/discovery/runtime.json) · [目标梯度校准](future_functional_compression/discovery/goal-calibration.json)
