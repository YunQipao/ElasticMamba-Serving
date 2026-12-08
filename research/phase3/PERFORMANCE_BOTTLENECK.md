# 性能瓶颈和优化

## 完整秩控制

A100 上冻结 130M 权重，统一做 FP32 验收。Rotated128 用原生缓存绕过算子后将每层 SSM 状态右乘同一个满秩基作为参照。其 Prefill、Decode、Conv 与旋转后的 SSM 缓存均通过数值门槛。由于秩仍为 128，其延迟差包含旋转路径及布局代价。

| 档位 | 同进程 Graph 请求中位数 ms，b1 / 128 / 128 |
|---|---:|
| Native Full | 167.79 |
| Packed Full | 154.35 |
| Rotated128 | 183.53 |
| BASS112 | 190.89 |
| 合并投影 BASS112 | 171.88 |
| SPAR112 | 189.31 |
| 合并投影 SPAR112 | 181.30 |
| GHOST2-112 | 164.29 |
| GHOST2-96 | 168.65 |

同一轮的 GHOST2 仅用于理解没有稠密旋转的物理路径。Phase 2 已记录其通用记忆质量失败。表为首轮机制试验，正式服务结果另列。

## Profiler 与 CUDA Event

Packed Full Decode 记录 74 次 cudaLaunchKernel，原 BASS112/SPAR112 和 Rotated128 为 170 次。组内两路 B/C 旋转使 BASS 每 token 有 48 次小 bmm，共 136.4 µs 的 operator self GPU 归因。合并后变成 24 次 GEMM，共 130.1 µs，Decode launch 数降至 98 次。Prefill 的 48 次矩阵乘在 profiler 中占 351.8 µs，合并后 24 次占 185.4 µs，但增加了整理 B/C 和分离输出的复制。把基乘法耗时与其底层 CUDA kernel 重复相加会高估占比。

Packed Full Decode 的输入/输出投影分别约 281/169 µs，BASS112 约 270/170 µs。主模型矩阵成本保留。强 Full 已有 Packed launch 优化，合并后的紧凑档仍多出投影及布局转换。Profiler 另保留卷积、SSD/SSU、归一化和复制的记录。CUDA Event eager 区间包含 host 逐条提交间隙，正式 Graph 请求中位数另计。

合并前后 Conv/SiLU 与 B/C 共享组保持不变。两种合并候选的逐层缓存、Prefill、Decode 和 Graph/eager 检查通过。相对各自原路径，合并投影使本轮 b1 BASS112 和 SPAR112 请求分别缩短约 10.0% 和 4.2%，仍慢于 Packed Full。**CONDITIONAL GO** ，限局部优化，硬件延迟差尚未消除。

[逐档 profiling、门禁和 Graph 结果](results/m130)

## 370M 紧凑 GPU 执行

370M 采用独立冻结的 BASS 基。Native、Packed、BASS112 及合并投影 BASS112 的短数值门禁和 b1/b8 Graph 对 eager 检查均通过。原生每请求 recurrent cache 为 52,101,120 B，BASS112 为 45,809,664 B，节省 12.08%。常驻模型加基为 1,476,139,008 B，原生模型为 1,473,386,496 B。

| 370M 档位 | b1 请求 ms | b8 请求 ms |
|---|---:|---:|
| Native Full | 361.67 | 613.32 |
| Packed Full | 329.61 | 600.94 |
| BASS112 | 390.60 | 697.36 |
| 合并投影 BASS112 | 378.31 | 683.22 |

合并投影的快路径依然比 Packed Full 慢约 14.8%（b1）和 13.7%（b8）。这些是同进程工程筛查，和 370M 更长距离的质量结论分别列报。 [370M GPU 账本](results/m370)

当前 Triton SSU 的 `BLOCK_SIZE_DSTATE` 使用 `next_power_of_2(dstate)`，按实际秩做 load mask。112 减少物理 state，但 112 与 128 的逻辑 tile 共同为 128。Profiler 记录 Packed Full、Rotated128、BASS112 Decode 的 SSU kernel 聚合分别为 91.1、91.1、89.4 µs，Conv＋SiLU kernel 为 72.6、91.4、91.1 µs。以名称聚合的 Prefill SSD kernel 分别为 2.260、2.186、2.186 ms。SPAR 的非均匀秩行含 13 个完整 128 层，观测到更高 SSD/SSU 聚合时间，但同一轮其它投影也更慢，不能将整个差异单独归给不规则秩。 [SSU 主实现](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/selective_state_update.py)

## SPAR 满秩层保留原坐标

13 个满秩层直接采用原坐标的 Packed 执行，其余层保留冻结 SPAR 秩和合并投影。满秩正交 Q 满足 SSM 转移标量与旋转可交换，计算端可保持原内积。实际比较把这 13 层的 SSM state 右乘原 Q 后和原 SPAR 对齐，Conv 缓存仍保持原坐标。等价检查与 b1/b15 Graph 门禁通过。

b1 Graph 请求为 168.74 ms，原 SPAR 路径为 189.31 ms，Packed Full 为 154.35 ms。Profiler 的 Decode CUDA launch 降至 85 次。256 MiB 预算的 b15 请求为 326.27 ms、TPOT 2.1098 ms，保留 258,048,000 B 的 batch 缓存。相对 Packed Full b13 的固定形状纯 Decode 吞吐增加约 1.6%，包含 Prefill 的生成 Token 吞吐增加约 1.2%。这是有方向性的饱和形状变化，幅度低于协议的实用服务门槛。 [满秩层复用的数值和资源账本](results/native128)

## HBM/L2 计数器限制

应用级 Nsight Compute 第一次附着运行 7 分 28 秒，仍未建立可见 CUDA 上下文，也未产出 kernel 计数。随后结束同环境剩余三个应用附着尝试。独立最小 CUDA 写入程序编译成功，90 秒 Nsight 限时结束并报告零 kernel。因此模型级 HBM/L2 计数 **BLOCKED**。上面的 kernel、复制、Event 时长来自实测 PyTorch/CUDA。没有用理论字节推算替代硬件计数。
