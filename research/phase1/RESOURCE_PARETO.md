# 资源与 Pareto

Phase 1 CUDA 资源矩阵 **BLOCKED**。TTFT、TPOT、真实吞吐、端到端、Graph 池、冷/热切换和 GPU 峰值均待测。当前能核对的是物理切片分配的数组字节，以及旧项目独立封存的边界。

|历史独立证据|数值|边界|
|---|---|---|
|State Debt 3D，130M，83% Packed Graph|batch16 热请求约快 6%，batch1 慢于最快 Packed Full|语言和记忆门槛失败，Packed 窄权重加副本约728 MiB，对 Native Full 约492 MiB|
|State Debt 3G，BASS96 vs Head18|同 13.5 MiB SSM core，语言 ΔNLL .01490 对 Gradient18 的 1.59076 与 Joint18 的 1.58559|Conv/权重/归一化并未共同匹配，无联合质量非劣性|
|State Debt 3H，130M，sparfull-112|实际 Conv+SSM 18.65625→16.40625 MiB，−12.06%。语言 ΔNLL 上界 .01139，三类记忆差下界 −3.98/−.78/−1.64pp|对最快 Full 的 batch1/16/32 慢 14.82%/6.46%/4.37%。同各 batch Native Full 热峰值较低。工作区仍含 128 维 scan|

正式比较应按 Head 或计算、缓存、权重分别匹配，并保留同质量 Pareto。缓存节省的可部署价值需真实测量并发或暂停会话容量，计入总权重、基、临时工作区及切换开销。多个物理模型同驻时叠加各自唯一 storage。共享布局要按实际底层 storage 去重，并计入适配器和热档位的额外副本。MatMamba 和量化 Full 均保留在待跑矩阵。

## 物理权重与缓存实分配

FP32 MiB，权重含一次 tied 词表/读出。缓存为单请求（batch 2 实测数组折算每请求）。各行是独立物理 tier，无 Adapter、预打包或 Graph 池。公开 checkpoint 文件为低精度权重，文件字节和 FP32 物理分配各自有定义。

|档位|130M 权重|130M Conv+SSM|370M 权重|370M Conv+SSM|
|---|---:|---:|---:|---:|
|Full|492.056|18.656|1405.131|49.688|
|Compute90|464.845|17.109|1296.356|45.047|
|Compute83|437.633|15.562|1223.839|41.953|
|Compute75|410.422|14.016|1115.064|37.312|
|Memory87|489.792|16.395|1399.102|43.664|
|Memory75|487.527|14.133|1393.072|37.641|
|Balanced|462.580|15.035|1290.326|39.586|

在较接近的 130M 缓存大小，Compute75 为 14.016 MiB，Memory75 为 14.133 MiB，权重分别 410.422、487.527 MiB。正式同预算质量仍需用对应的已校准模型测量。 [130M](results/mamba2-130m-cpu-fp32.json) · [370M](results/mamba2-370m-cpu-fp32.json)
