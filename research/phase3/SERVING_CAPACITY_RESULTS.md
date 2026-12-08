# 缓存容量、吞吐与 Goodput

## 同 recurrent 预算的固定请求

A100 FP32，128 Prefill ＋ 128 Decode。容量来自实际分配的 Conv＋SSM buffer。256 MiB 指 persistent recurrent cache，不含权重、Graph 池与 workspace。下表为已通过数值门禁的 Graph 热请求中位数。

| 执行档 | batch | 实际 recurrent 字节 | 请求 ms | TPOT ms | Decode token/s |
|---|---:|---:|---:|---:|---:|
| Packed Full | 13 | 254,312,448 | 286.29 | 1.857 | 6,999 |
| BASS112 | 13 | 223,641,600 | 347.64 | 2.345 | 5,544 |
| SPAR112 | 13 | 223,641,600 | 333.68 | 2.227 | 5,836 |
| BASS112 | 15 | 258,048,000 | 348.79 | 2.300 | 6,523 |
| SPAR112 | 15 | 258,048,000 | 353.11 | 2.334 | 6,426 |

同缓存预算下，更大的物理 batch 没有抵消 Compact State 的每步时间。此处是固定形状传入 Token 的真实 GPU 吞吐，服务回放的排队与完成时间另测。 [batch 13](results/capacity13) · [batch 15](results/capacity15)

在固定 13→15 的形状下，要超过 Packed Full 的 Decode token/s，紧凑路径的 TPOT 需约 2.143 ms 或以下。该数只由这组实测 Full TPOT 和实际 batch 比推得。

## 固定 SLO 的真实 GPU 回放

每轮 48 条，同负载采用两个配对种子。表中 Goodput 为每轮合格请求数除以到达开始至最后排空的时间，跨轮取中位。固定 SLO 为 TTFT 350 ms、端到端 900 ms、TPOT 12 ms。真 GPU 前向、时钟驱动的到达及排队在同一主机运行。记录完整的 P50/P95/P99、请求/Token 吞吐与逐请求延迟。

| 档位 | 调度 | 缓存 MiB | 负载 | Goodput req/s | 两轮 Goodput | TTFT/TPOT/E2E P95 ms |
|---|---|---:|---|---:|---|---|
| BASS112 | continuous | 256 | burst | 0.97 | 0.97/0.97 | 1344.8/13.3/1543.8 |
| BASS112 | continuous | 256 | high | 9.45 | 5.96/12.94 | 791.9/13.5/1182.0 |
| BASS112 | continuous | 256 | low | 8.09 | 9.12/7.07 | 91.8/7.2/421.1 |
| BASS112 | continuous | 384 | burst | 0.25 | 0.50/0.00 | 1271.6/21.6/1683.1 |
| BASS112 | continuous | 384 | high | 2.48 | 3.04/1.92 | 680.6/20.7/1322.7 |
| BASS112 | fcfs | 256 | high | 1.55 | 1.48/1.63 | 2807.1/1.1/2862.2 |
| BASS112 | fixed | 256 | burst | 3.16 | 3.15/3.16 | 1447.6/15.9/1695.9 |
| BASS112 | fixed | 256 | high | 7.68 | 6.31/9.06 | 866.6/15.3/1161.3 |
| BASS112Joint | continuous | 256 | burst | 0.98 | 0.98/0.99 | 1313.6/13.0/1514.2 |
| BASS112Joint | continuous | 256 | high | 9.92 | 7.83/12.01 | 725.3/12.9/1112.0 |
| BASS112Joint | continuous | 256 | low | 8.08 | 9.10/7.06 | 89.6/6.6/399.3 |
| PackedFull | continuous | 256 | burst | 4.33 | 4.59/4.06 | 1222.5/10.6/1446.1 |
| PackedFull | continuous | 256 | high | 12.25 | 9.68/14.82 | 673.7/10.8/982.0 |
| PackedFull | continuous | 256 | low | 8.13 | 9.17/7.09 | 92.9/5.8/333.2 |
| PackedFull | continuous | 384 | burst | 1.07 | 1.07/1.07 | 1133.4/16.7/1384.8 |
| PackedFull | continuous | 384 | high | 10.96 | 6.94/14.98 | 575.9/15.6/1046.6 |
| PackedFull | fcfs | 256 | high | 2.58 | 2.29/2.88 | 2161.3/0.8/2205.4 |
| PackedFull | fixed | 256 | burst | 4.82 | 4.55/5.08 | 1288.1/12.4/1472.9 |
| PackedFull | fixed | 256 | high | 12.31 | 10.68/13.94 | 730.6/12.3/922.6 |
| SPAR112 | continuous | 256 | burst | 0.95 | 0.95/0.95 | 1382.5/13.6/1583.6 |
| SPAR112 | continuous | 256 | high | 7.72 | 6.09/9.36 | 795.0/13.3/1179.4 |
| SPAR112 | continuous | 256 | low | 8.07 | 9.09/7.06 | 93.1/6.9/432.4 |
| SPAR112Joint | continuous | 256 | burst | 0.98 | 0.98/0.98 | 1316.0/13.0/1515.5 |
| SPAR112Joint | continuous | 256 | high | 8.57 | 5.71/11.43 | 762.1/13.3/1148.9 |
| SPAR112Joint | continuous | 256 | low | 8.08 | 9.11/7.06 | 96.0/6.5/411.1 |
| SPAR112Native128 | continuous | 256 | burst | 3.06 | 3.07/3.06 | 1255.1/12.6/1444.2 |
| SPAR112Native128 | continuous | 256 | high | 11.78 | 9.69/13.86 | 663.1/12.6/1049.9 |
| SPAR112Native128 | continuous | 256 | low | 8.10 | 9.13/7.08 | 90.9/6.9/372.5 |
| mixed | continuous | 256 | burst | 3.41 | 3.41/3.40 | 1554.0/13.5/1819.8 |
| mixed | continuous | 256 | high | 6.13 | 5.46/6.80 | 985.9/13.8/1352.1 |
| mixed | continuous | 256 | low | 8.08 | 9.09/7.08 | 93.3/8.6/567.5 |

满载 arena 的 Graph 会对空槽执行 Decode，各路由逐条 Prefill。连续批处理每八步接纳一组请求。混合档依据固定长度交替选择，短请求走 Full，长请求走 BASS112，两个 arena 共用底层权重。固定批处理等待上个批次排空，FCFS 单请求执行。模型、基、Graph 池、状态、staging 与 allocator 峰值均记入账本。这些结果覆盖本机固定 Token 回放，与生产网络、chunked-prefill 和高效 ragged scheduler 分开判断。

[独立轮次与完整分位数](results/serving-summary.json) · [逐请求原始时序](results/serving)

## 暂停率和总 allocator 限额

各方案同时受 256 MiB recurrent 和 1,536 MiB CUDA allocator 限额。暂停 100 ms 后从原配置恢复。FP32 host offload 使用锁页存储，并为其它请求释放 GPU 状态槽。Top-level PyTorch allocator 不含驱动上下文外部内存。

| 档位 | 暂停率 | 暂停位置 | 负载 | Goodput req/s | 两轮 Goodput | Host 存出/恢复总 ms | reserved 峰值 MiB |
|---|---:|---|---|---:|---|---|---:|
| BASS112Joint | 100% | resident | burst | 1.80 | 0.89/2.71 | 0.0/0.0 | 1122.0 |
| BASS112Joint | 50% | resident | burst | 1.92 | 0.95/2.89 | 0.0/0.0 | 1122.0 |
| BASS112Joint | 100% | resident | high | 4.00 | 4.06/3.93 | 0.0/0.0 | 1107.0 |
| BASS112Joint | 50% | resident | high | 5.93 | 6.26/5.59 | 0.0/0.0 | 1107.0 |
| PackedFull | 100% | host | burst | 0.00 | 0.00/0.00 | 50.8/51.6 | 1118.0 |
| PackedFull | 50% | host | burst | 0.26 | 0.51/0.00 | 25.2/24.4 | 1118.0 |
| PackedFull | 100% | resident | burst | 4.77 | 4.78/4.77 | 0.0/0.0 | 1118.0 |
| PackedFull | 50% | resident | burst | 3.96 | 3.95/3.96 | 0.0/0.0 | 1118.0 |
| PackedFull | 100% | host | high | 1.94 | 0.00/3.88 | 525.5/50.9 | 1139.0 |
| PackedFull | 50% | host | high | 4.57 | 1.36/7.78 | 151.0/24.5 | 1139.0 |
| PackedFull | 100% | resident | high | 10.56 | 9.08/12.05 | 0.0/0.0 | 1139.0 |
| PackedFull | 50% | resident | high | 9.02 | 7.42/10.62 | 0.0/0.0 | 1139.0 |

## 阶段结论

SPAR 满秩层复用在 b15 的固定形状约达到 7,110 Decode token/s，相对同缓存 Packed Full b13 约 **+1.6%**。实际到达回放的低/高/突发 Goodput 分别为 **8.10 / 11.78 / 3.06 req/s**，匹配的 Packed Full 连续批处理为 **8.13 / 12.25 / 4.33 req/s**。高负载一轮近似持平，另一轮较慢。突发两轮均较慢。

混合共享在高负载为 6.13 req/s，在突发为 3.41 req/s。暂停负载下，Packed Full 驻留在 100% 暂停的高负载达到 10.56 req/s，紧凑驻留和锁页 offload 分别为 4.00/1.94 req/s。锁页保存及同步的成本真实进入请求时钟。容量收益为实测，GPU 单次效率缺口在优化后缩小。当前固定 SLO 和已测场景对扩展 serving 的判断为 **NO-GO**。生产级 chunked-prefill、动态变批与网络场景未在本机回放中覆盖。
