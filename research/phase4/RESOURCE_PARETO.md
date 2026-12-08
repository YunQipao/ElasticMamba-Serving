# 实际资源账本与 Pareto

硬件为 A100-SXM4-40GB，Mamba 原生和强 Packed 模式为 FP32。执行同一请求配置并用物理状态。现阶段只计阶段内实际模型/工作区与 profiler 指标。发现后的 C 切片与质量未确认的 64 档只做形状探针。BF16 仍 **BLOCKED**。继承 Phase 3 的 Nsight HBM/L2 计数 **BLOCKED**，不从 FLOPs 和估算流量生成硬件计数。

| 历史强对照 | 本阶段定位 |
|---|---|
| Native/Packed Full | 权重、TTFT、TPOT、稳定前缀及全请求比较的共同参考 |
| BASS/SPAR112 | Phase 3 紧凑执行。优化后的满层复用与合并投影都进入新筛查 |
| GHOST2 112/96/64 | 物理坐标机制的同秩精度和速度对照 |
| 官方 MatMamba | 沿用 Phase 2 已运行的不同 tokenizer/预训练参考。b1 128/128 官方 level 1/2 为 231.55/214.99 ms |
| 官方 Quamba2 | 沿用 Phase 3 真实 CUDA/存储，130M 三种精度未过通用质量，因此独立列出 |
| 单次暂停 INT8 | Phase 3 实配 5,554,176 B，较 19,562,496 B 省 71.6%，六项记忆过门槛。恢复后的活跃 state 仍为 FP32 |
| 130M Head / Minitron 式 Residual | 复用冻结 Head 映射，和当前残差幅值选宽度在同一发现库比较 |

State 检查点压缩与暂停负载使用不同生命周期，资源账本不能合并。 [Phase 3 量化与暂停](../phase3/QUANTIZATION_BASELINES.md) · [Phase 2 官方参考](../phase2/RESOURCE_PARETO.md)

## 分块融合的 CUDA 复验

128 Prefill ＋128 Decode。每个形状三次同进程热 Graph 中位数。门禁未通过的形状不纳入性能。模型权重加 basis 与 GPU persistent cache 按实际字节计费。

| 档 / 实现 | batch | TTFT ms | TPOT ms | 请求 ms | cache MiB | 模型加基 MiB | 活跃峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Block16Future64-control | 1 | 37.79 | 1.065 | 173.43 | 9.66 | 492.25 | 533.97 |
| Block16Future64-control | 16 | 48.13 | 2.298 | 342.38 | 154.50 | 492.25 | 801.01 |
| Block16Future64-fused | 1 | 34.91 | 0.995 | 162.22 | 9.66 | 492.25 | 533.99 |
| Block16Future64-fused | 16 | 47.38 | 1.892 | 289.57 | 154.50 | 492.25 | 801.02 |
| Block16LM112-control | 1 | 37.29 | 1.065 | 173.42 | 16.41 | 492.25 | 541.05 |
| Block16LM112-control | 16 | 57.70 | 2.368 | 360.84 | 262.50 | 492.25 | 914.26 |
| Block16LM112-fused | 1 | 35.03 | 1.013 | 164.13 | 16.41 | 492.25 | 541.06 |
| Block16LM112-fused | 16 | 57.46 | 2.127 | 329.76 | 262.50 | 492.25 | 914.27 |
| Block32Future96-control | 1 | 36.25 | 1.108 | 178.09 | 14.16 | 492.43 | 538.69 |
| Block32Future96-control | 16 | 55.85 | 2.414 | 364.80 | 226.50 | 492.43 | 876.51 |
| Block32Future96-fused | 1 | 34.94 | 1.056 | 170.10 | 14.16 | 492.43 | 538.70 |
| Block32Future96-fused | 16 | 55.44 | 2.062 | 319.39 | 226.50 | 492.43 | 876.52 |
| PackedFull-control | 1 | 31.63 | 0.940 | 152.03 | 18.66 | 492.39 | 1038.61 |
| PackedFull-control | 16 | 58.58 | 1.904 | 302.23 | 298.50 | 492.39 | 1446.56 |
| SPAR112Native128-control | 1 | 35.65 | 1.049 | 169.94 | 16.41 | 492.74 | 728.54 |
| SPAR112Native128-control | 16 | 57.69 | 2.148 | 332.69 | 262.50 | 492.74 | 1105.37 |

代码对两条逻辑同一基的路径检查逐层实物缓存。活跃峰值是 CUDA allocator 的运行内记录，含本进程仍驻留的对照与工作区，缓存列为单档物理持久分配。投影耗时和 kernel 次数在 profiler 原始结果分别保留。

[融合原始结果](results/fused) · [汇总](results/fused-summary.json)

96 和 112 的 SSM 更新仍使用 128 配置桶。64 则跨到 64 bucket。融合 64 的 b16 请求为 289.57 ms，对 Packed Full 302.23 ms，省 4.19%。其 b16 实配 cache 为 162,004,992 B，Packed Full 为 312,999,936 B。64 档在新发现库缺少质量资格。

## 原生 B/C 学生实现筛查

用独立质量评估的同一 112 B/C KD 合并检查点直接完成空状态 Prefill 和 Decode。FP32 Prefill、Decode、各层 Conv/SSM 和 Graph/Eager 通过。这里的 Packed Full 使用同一轮内预打包权重，学生为未打包的原生窄模型。下表取同进程三次热 Graph 的中位数，长度 128/128。

| Batch | 模型 | TTFT ms | TPOT ms | 完整请求 ms | 实际 recurrent 字节 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 原生 B/C KD112 | 32.40 | 1.047 | 166.03 | 17,190,912 |
| 1 | Packed Full | 31.01 | 0.949 | 152.32 | 19,562,496 |
| 16 | 原生 B/C KD112 | 56.95 | 1.931 | 304.19 | 275,054,592 |
| 16 | Packed Full | 60.27 | 1.971 | 312.99 | 312,999,936 |

学生的 513,583,872 字节权重已合并，无运行时 Adapter 或旋转基。缓存每会话减少 12.12%。该通用计时工具的 Packed `weight_bytes` 只遍历 Parameter，会漏掉 Packed Buffer。Packed 总账使用显式去重后的 `packed_bytes`，已有 Full 总量为 515,958,528 字节。b16 的 2.81% 小幅改善低于 5% 门槛，b1 更慢，同进程筛查亦未通过统计复验要求。 [实现及原始计时](results/native112/implementation.json) · [融合账本](results/fused-summary.json)

### 同等 Packed 学生复验

同一个合并检查点接入继承的 PackedMixer，较该学生原生路径的 logits 与缓存门禁通过，双方 Graph/Eager 通过。b1 TTFT/TPOT/完整请求分别为学生 33.12 ms/0.958 ms/155.32 ms、Full 32.00 ms/0.932 ms/151.02 ms。b16 对应学生 58.20 ms/1.836 ms/293.19 ms，Full 57.06 ms/2.003 ms/313.49 ms。学生 b16 同进程请求缩短 6.48%，b1 增加 2.85%。显式去重权重含 Packed Buffer 为学生 513,926,400 B 与 Full 516,307,200 B。该 112 检查点的六项独立记忆下界尚未全部过线，仍属于发现性性能。正式独立进程计时未触发。 [Packed 学生门禁及资源](results/native-nesting/packed-student.json)

## Residual 与 Head 的同等优化筛查

同等预打包的 128/128 b1/b16 请求分别为 Full 149.05/302.68 ms、Magnitude704 151.05/298.23 ms、GradientAnchor20 154.46/277.06 ms。对两种窄模型，b1 同进程筛查时间均高于 Full。b16 Head20 的减时伴随实际缓存缩减，Residual 保留完整内部 24 Head，缓存不变。两条路线目前都有质量缺口，不能形成正式的同质量时延前沿。 [权重、缓存、TTFT 与 TPOT](results/width-comparison) · [质量及完整秩推导](RESIDUAL_WIDTH_ELASTICITY.md)

百万训练终点保持同一 112 原生几何，复测实际缓存仍为 17,190,912 B/会话。该最终模型和新确认库绑定，学生原生 Graph 在 b1/b16 运行 168.25/304.05 ms，对同轮 Packed Full 的 152.68/305.56 ms。质量下界最低为 −7.23 pp，停止正式独立进程计时及规模扩展。262,144 Token 的同等 Packed 数字对应其自己的检查点。 [百万学生执行验证](results/budget-confirmation/confirmation/implementation.json)
