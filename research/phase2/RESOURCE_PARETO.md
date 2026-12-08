# 实际资源与 Pareto

## 正式条件

130M A100 FP32。BASS112 与 SPAR112 在确认推理和计时推理中使用同一预训练权重、Conv 后子空间及实际层秩。运行时另验收空状态与缓存 Prefill、逐 Token Decode、Conv/SSM 末状态和 Graph/eager 一致性。Native Full、Packed Full 用相同 Token 形状和精度。正式请求无采样、网络和排队。报告的峰值包含该进程执行模型构建、正确性检查和计时的实际 allocator 峰值，保留运行区间峰值与 Graph capture allocator 差值。后者是归因估计，按单独进程记录。

## 物理存储账本

| 模型 | 权重及执行缓冲，不含基 | 基 | 每会话 Conv + SSM | 较 Native Full 缓存 |
|---|---:|---:|---:|---:|
| Native Full | 515,958,528 B | 0 B | 19,562,496 B | 0 |
| Packed Full | 516,307,200 B | 0 B | 19,562,496 B | 0 |
| BASS112 | 515,958,528 B | 1,376,256 B | 17,203,200 B | −12.06% |
| SPAR112 | 515,958,528 B | 1,376,256 B | 17,203,200 B | −12.06% |

同一模型的 Adapter 字节为 0。Full 卷积状态每会话 688,128 B，SSM 18,874,368 B。两个紧凑档保留完整的 Conv，物理 SSM 减为 16,515,072 B。BASS 均匀 112，SPAR 层秩不同但总 rank 相同。统计实际分配的唯一下层 storage。权重与基、Graph、临时块分开计费，未将名义 rank 等同于整体显存。

## 基线解释

- Phase 1 的 GHOST2-112 实测有缓存与时间节省。本轮 GHOST2-112 的三个记忆域未达通用质量门槛，资源结果单列为历史数据。
- State Debt SPARFull-112 是同一固定选择方案的历史参考。其部署用非均匀持久状态，Prefill 扫描工作区补到 128。本项目采用相同秩与基，直接按每层实际秩运行，保留 Full Conv/投影。方案和计时引擎的区别单独归因。
- 紧凑状态实现可复验 Conv 后旋转及紧凑 Prefill/Decode，是 SPARE 机制级对照。上游仍是草案，本项目不声称复现其 Granite、分配器或在线调度吞吐。

130M 官方 MatMamba 在各自 Prefill/Decode 和 Graph 门禁通过。level 1/2 的 b1、128/128 热请求分别为 231.55/214.99 ms，沿用相同模型权重与官方 tokenizer，模型权重常驻均为 518,894,592 B。该检查点沿用独立 FineWeb 训练与不同 tokenizer，展示可执行前缀档位，仅作外部参考。 [MatMamba 原始结果](results/matmamba)

## 数值诊断边界

130M Native BF16 的 Prefill 相对 L2 为 0.01430，Decode 为 0.03917。仅将 SSM cache 改为 FP32 后，Decode 相对 L2 为 0.04209；两条路径均超过既有 2e-5 门槛，BF16 **BLOCKED**。130M Compute83 在复验的对齐权重路径中，batch 1/16 的短请求 logits 门禁通过，各有一个 SSM 缓存比较失败，配置 **BLOCKED**。 [BF16](results/bf16) · [Compute83 b1](results/compute83-b1) · [Compute83 b16](results/compute83-b16)

Compute83 两次失败都是最后一层的 Prefill SSM 缓存（相对 L2 为 2.327×10⁻⁵ 和 2.043×10⁻⁵）。正式计时另有两个完整轮次的长门禁排除：Native Full b1 r2 的 Decode 相对 L2 为 2.170×10⁻⁵，SPAR112 b32 r1 为 2.523×10⁻⁵。两例 Top1 一致但均保留失败并从延迟汇总排除。SPAR112 首次 b16 进程总墙钟 8 分 12 秒，包含独立进程初始化、冷编译、数值检查及计时；热请求延迟与安装/编译启动费用分别列账。

## 同时驻留与共享

在相同 130M 预训练权重上同时驻留 Full、BASS112、SPAR112。逐请求创建空 cache，三条路由的 Prefill、Decode 与 Conv/SSM 数值门禁全部通过。下表热请求为 eager batch 1、64/32、交错三次的中位数。冷项计追加布局构造与 GPU 同步，从公共基座已经装入后开始。

| 执行布局 | 唯一权重＋投影基 | 附加布局构造 ms | Full / BASS / SPAR 热请求 ms |
|---|---:|---:|---:|
| 三个独立模型 | 1,550,628,096 B | 57.8 | 564.71 / 579.74 / 578.57 |
| 真共享一份基座 | 518,711,040 B | 37.3 | 562.56 / 584.25 / 582.76 |
| 共享 State 加额外 Packed Full 热档 | 1,035,018,240 B | 536.0 | 495.90 / 578.85 / 579.46 |

真共享相对三个独立模型少 66.55% 权重和基存储。该机制只改变持久权重引用，保留各档独立的 cache 与投影基。热 Full 另付预打包 storage。表格只覆盖设备上同进程热路由和布局构造，尚无混合在线负载或同驻 Graph 池加速结论。Head 的分段 GEMM、拼接和 stride 开销属于 Phase 1 的共享路径，尚未出现可用于 Phase 2 正式同质量测试的 Head 档。 [原始路由账本](results/shared-state)

## 独立进程计时结果

每轮为新进程中的三次热 Graph 请求中位数，下表先按进程聚合，再跨轮取中位数。TTFT 含 cache 清零与 Prefill。吞吐列为 Decode tokens/s。数值门禁失败单列，保留原始记录。进程峰值采用 PyTorch allocated 计量，另存 reserved、热区间峰值、捕获净增量及临时残差。

| batch / Prefill / Decode | 档位 | 有效进程 | TTFT ms | TPOT ms | 请求 ms | Decode tokens/s | 进程峰值 MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| b1-p128-d128 | Full | 2 | 31.23 | 1.061 | 167.29 | 942.2 | 898.27 |
| b1-p128-d128 | PackedFull | 3 | 31.46 | 0.944 | 152.25 | 1059.7 | 1280.54 |
| b1-p128-d128 | BASS112 | 3 | 33.01 | 1.170 | 182.82 | 854.9 | 991.14 |
| b1-p128-d128 | SPAR112 | 3 | 33.01 | 1.199 | 187.07 | 834.3 | 991.14 |
| b16-p256-d64 | Full | 3 | 73.52 | 1.908 | 195.63 | 8387.0 | 2084.15 |
| b16-p256-d64 | PackedFull | 3 | 77.58 | 1.826 | 194.48 | 8764.7 | 1587.36 |
| b16-p256-d64 | BASS112 | 3 | 76.46 | 2.201 | 217.28 | 7270.4 | 2058.29 |
| b16-p256-d64 | SPAR112 | 3 | 75.74 | 2.262 | 220.74 | 7072.1 | 2059.27 |
| b32-p1024-d128 | Full | 3 | 570.28 | 2.397 | 876.80 | 13347.4 | 2551.02 |
| b32-p1024-d128 | PackedFull | 3 | 611.10 | 2.331 | 909.50 | 13727.7 | 2947.24 |
| b32-p1024-d128 | BASS112 | 3 | 602.39 | 2.743 | 953.30 | 11667.6 | 3031.21 |
| b32-p1024-d128 | SPAR112 | 2 | 583.54 | 2.784 | 939.92 | 11494.0 | 3025.65 |

以每种形状最快的合格 Full 路径作配对参考，正值表示紧凑档耗时更高。

- BASS112 b1-p128-d128 +18.80% 相对 PackedFull，b16-p256-d64 +11.84% 相对 PackedFull，b32-p1024-d128 +7.44% 相对 Full。
- SPAR112 b1-p128-d128 +22.87% 相对 PackedFull，b16-p256-d64 +13.53% 相对 PackedFull，b32-p1024-d128 +6.16% 相对 Full。

Graph 捕获期间 allocator 可能释放普通池，净 reserved 变化可为负值。Graph 私有池按 allocator 的池标识单独归集。临时残差指标包含未专门拆分的活跃 workspace、激活和 allocator 舍入。

[按轮详细账本](results/resource-summary.json) · [正式原始结果](results/performance) · [首轮容量脚本失败时保留的门禁](results/first-round-capacity-failure)

## 实际驻留容量

缓存专用预算固定为 256 MiB。逐会话实际分配并运行 32-token Prefill 和三个 Decode 步，随后用相同缓存预算跑最大 batch。轮转请求固定其原状态布局。拷贝耗时是同档设备内状态复制的参考。

| 档位 | 稳定驻留 / 最大验证 batch | 池实际分配 MiB | 同档状态复制 ms |
|---|---:|---:|---:|
| Full | 13 / 13 | 242.53 | 0.294 |
| PackedFull | 13 / 13 | 242.53 | 0.301 |
| BASS112 | 15 / 15 | 246.09 | 0.257 |
| SPAR112 | 15 / 15 | 246.09 | 0.764 |

该容量上限适用于实验设置的 recurrent 缓存预算。服务总显存还包括权重、投影基、Graph 与临时开销。轮转与固定 batch 的结果适用于单机设备实验。

## Graph 实际私有池

| 档位 | batch 1 | batch 16 | batch 32 |
|---|---:|---:|---:|
| Full | 22.00 MiB | 22.00 MiB | 22.00 MiB |
| PackedFull | 2.00 MiB | 22.00 MiB | 22.00 MiB |
| BASS112 | 2.00 MiB | 22.00 MiB | 22.00 MiB |
| SPAR112 | 2.00 MiB | 22.00 MiB | 22.00 MiB |

[Graph 私有池分段账本](results/graph-ledger)

## 官方 Quamba2 量化 Full

官方 130M W4A16 检查点在独立 PyTorch 2.4.0+cu121 环境完成实际加载、128-token Prefill 和 8 步有限 Decode。唯一常驻模型 storage 为 88,744,416 B，相对 FP32 Native Full 小 82.80%。同一冻结库中，语言 ΔNLL 点值 +0.3183、上界 0.3497，颜色/数字/关系差下界 −5.47/−2.50/−7.19 pp。该模型通过运行探针，未通过通用质量门槛，因此速度不进入正式同质量 Pareto。 [官方结果](results/quamba2-summary.json) · [实际加载与存储](results/quamba2/smoke.json)
