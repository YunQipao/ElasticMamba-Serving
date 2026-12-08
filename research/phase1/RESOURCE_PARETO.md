# 资源与 Pareto

Phase 1 完成 A100 静态筛查，原始 GPU 结果及 CPU 物理字节均可核验。多档常驻权重和冷/热档位切换已实测。独立进程 GPU 峰值、单独 Graph 池字节与真实网络并发仍待验收。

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

## 首次 CUDA 筛查

A100、130M、FP32、batch1、128 Prefill ＋ 128 Decode、九次热重复。Native Full、Reordered Full、Memory87、Memory75 的短请求数值和首轮 Graph 末步/缓存对比通过。所列候选和 Native 使用同一代码路径上的适用 Graph 优化。本表端到端仅包含 GPU 上固定 Token 的请求，不含网络、采样或排队。

|物理档位|Graph TTFT ms|Graph TPOT ms|完整请求 ms|相对 Native 完整请求改善|
|---|---:|---:|---:|---:|
|Native Full|31.799|1.019|162.192|0%|
|Reordered Full|31.876|1.021|162.614|−0.26%|
|Memory87|32.001|1.054|167.066|−3.01%|
|Memory75|31.895|1.009|161.075|+0.69%|

Memory75 的真实 Conv+SSM 缓存比 Full 小约 24.25%，首轮延迟差未过 5% pilot 门槛，尚无质量匹配或真实并发结论。四个 Head 缩减档因 CUDA 因果卷积 stride 约束失败，保留于 [原始记录](results/cuda-130m-b1-v1/)。首轮过程内峰值混有对照模型和 Graph 池，按原口径封存。

## 130M 对齐修复后的 batch 16

A100、FP32、128/128、九次重复，所有设置通过短请求 logits/Conv/SSM 门禁以及 128 步 Graph/Eager Decode 数值对比。下表以同轮最快 Graph Full 为参照。区间是同次进程内的非配对重复重采样，描述当前噪声范围。

|档位|Graph TTFT ms|Graph TPOT ms|请求 ms|改善与 95% 重复区间 %|
|---|---:|---:|---:|---:|
|Native|55.24|1.981|308.86|−1.40 [−9.3,+8.5]|
|ReorderedFull|55.30|1.948|304.59|0|
|Compute90|54.17|2.018|312.42|−2.57 [−10.3,+5.4]|
|Compute83|48.93|1.980|302.52|+0.68 [−11.9,+9.5]|
|Compute75|45.12|1.966|296.78|+2.57 [−4.7,+14.4]|
|Memory87|55.07|1.940|303.38|+0.40 [−5.9,+10.5]|
|Memory75|53.22|1.870|292.61|+3.93 [−5.9,+12.6]|
|Balanced|53.78|1.979|307.16|−0.84 [−7.8,+8.3]|

没有候选达到 5% 筛查参考线。Compute90/83 在相同优化的 Eager 整请求也慢约 6–7%。本轮用同一随机排序比较物理形状。发现验证选择的校准顺序须独立记录。 [逐次结果](results/cuda-130m-b16-v4/)

130M 修复版 batch1，最快 Full 为 162.43 ms，Compute90 为 173.66 ms，Compute75 为 172.96 ms，Memory75 为 160.17 ms。Compute83 的缓存数值拒绝保留，时延为空。 [batch 1 修复版](results/cuda-130m-b1-v4/)

370M batch1 下，最快 Full 为 353.17 ms。Compute90 375.47 ms，Compute83 366.91 ms，Compute75 330.25 ms，Memory75 351.20 ms，Balanced 380.46 ms。Compute75 改善 6.49%，同进程重复区间 [2.36%,15.01%]，是具有复验价值的静态图路径。速度用固定随机重排形状测量，后续校准档的质量须与其自身性能记录绑定。 [370M 原始数据](results/cuda-370m-b1-v4/)

隔离环境尚缺 Quamba CUDA 后端。官方列出 130M/370M 的低比特系列，130M W8A8 检查点页面已核查。无新的量化 Full 实跑证据。旧 INT8 checkpoint codec 的作用范围保留在继承文档中。 [官方代码与构建说明](https://github.com/enyac-group/Quamba#model-zoo) · [130M W8A8](https://huggingface.co/ut-enyac/quamba2-130m-w8a8)

## 两档共驻与请求切换

A100、130M、Compute90/83，batch 2，128-token Prefill。共享档位的矩阵为同一全宽物理重排权重的分段视图，小型深度 Conv 参数按档位打包。按 underlying storage 指针去重，仅权重分配如下。

|驻留方式|实际权重 MiB|
|---|---:|
|两份独立窄档|902.478|
|Native Full 加两份独立热档|1394.535|
|一份重排 Full 加两个共享档|493.521|

两个热档的短 Prefill 输出与独立实现通过原门槛，relative L2 为 1.48e−7 和 4.17e−7。共享两档比两份独立档少 45.31% 权重，包含常驻 Full 及小型 Conv 副本。该比值仅针对所列权重，不含 Graph、活跃状态和过程工作区。

冷切换定义为 Full 已在 GPU 常驻时临时构建档位。三次中位构建 30.15/29.68 ms，到首 logits 共 66.79/66.88 ms。热切换对照每种方式 18 个新请求，独立档固定/交替 33.18/33.21 ms，共享固定/交替 36.02/36.06 ms。每次重置为空状态，无历史 replay，无 Adapter。本表不覆盖磁盘冷加载与完整网络服务。 [切换原始数据](results/switch-130m-v10/)

## 官方 MatMamba 对照

130M FineWeb、FP32、A100、batch1、128/128。官方 Full 和 50% 档的短 logits 及 Graph/Eager 门禁通过。Graph 请求中位数为 244.85 ms、213.02 ms，同基座 50% 档约快 13.0%。该运行形态保留完整 494.86 MiB 权重。计算与质量来自其独立的预训练基座，GPT-2 tokenizer 与 Mamba2 的 NeoX tokenizer 不同。 [MatMamba 原始数据](results/matmamba-130m-v9/)

## Packed 强 Full 对照

370M 的同 Token、batch1、128/128、FP32 对照。复用旧 PackedMixer，在本项目固定请求缓存入口运行。布局只留一个物理 Packed 副本。两个档位的短请求全 logits、Prefill/Decode Conv/SSM，以及 128 步 Graph 对比均通过。

|档位|权重 MiB|Conv+SSM MiB|Graph TTFT ms|TPOT ms|请求 ms|
|---|---:|---:|---:|---:|---:|
|Packed Full|1406.00|49.688|62.40|2.082|328.95|
|Packed75|1115.73|37.312|62.68|1.833|297.25|

Packed75 在相同优化下改善 9.64%，同进程重复区间 [5.32%,14.35%]，一个静态请求的 FP32 权重和 Conv+SSM 也有真实减少。Eager 整请求反而慢约 1.24%。统计区间仅涵盖九次热重复。计时使用随机重排的形状，已适配档位需要重新做数值与同质量计时。 [Packed 原始数据](results/packed-370m-b1-v13/)

共享前缀的 batch16 128/128 Compute90 通过短请求及全 Decode Graph 门禁，热 Graph 请求中位数为 601.86 ms。同形状的独立物理模型为 312.42 ms。共享矩阵引入分段投影和拼接，当前布局对省驻留权重有效，但该形状没有整请求提速。 [共享执行原始数据](results/shared-130m-b16-v6/)

单轴权重匹配范围受物理结构限制。130M Memory75 仍有 487.53 MiB 权重，已大于 Compute90 的 464.85 MiB。仅降低 State Dimension 改动主要是共享 B/C 投影与卷积，有限秩内无法和这些物理 Head 档达到同权重。接近缓存点为 Compute75 14.016 MiB 与 Memory75 14.133 MiB。该近似等缓存点不等价于等权重，现有历史与新发现质量均按具体配置给出。

## batch 32 的 256 Prefill＋64 Decode

130M、A100、FP32，原 seed 的物理形状复验，Native Full 与 Memory75 的短请求及 Graph 逐步输出门禁通过。

|配置|Conv+SSM MiB|Graph TTFT ms|Graph TPOT ms|GPU 请求 ms|Decode Token/s（含 Prefill）|
|---|---:|---:|---:|---:|---:|
|Native Full|597.00|144.78|2.393|297.97|6873.2|
|Memory75|452.25|136.64|2.184|276.40|7409.5|

缓存减少 144.75 MiB、24.25%。时延改善 7.24%，同一进程九次热重复的描述性区间约 [7.16%,7.26%]。这里的并行会话固定入同一批，未包含动态到达、调度或服务限额。该结果是随机状态坐标的形状复验。 [完整复验](results/cuda-130m-b32-v13/) · [前一次部分结果](results/cuda-130m-b32-v7/)

## 同一 GHOST2 校准映射的质量与资源配对

130M、A100、FP32、batch32、256/64，使用与发现验证相同的固定坐标前缀。三种配置均通过短请求及 Graph 检查。软件和输入固定，数据质量单列在同一映射的验证 bank。

|档位|Graph 请求 ms|改善与热重复区间|Conv+SSM MiB|语言 ΔNLL|颜色、数字、关系|
|---|---:|---:|---:|---:|---|
|Native|298.00|0|597.00|0|20、13、15 / 32|
|GHOST2 112|288.08|3.33% [3.31%,3.38%]|524.63|+0.00480|20、12、14 / 32|
|GHOST2 96|276.71|7.14% [7.10%,7.21%]|452.25|+0.01287|19、11、12 / 32|

112 档实测少 72.38 MiB，保留质量的发现结果较好。96 档在该 batch 同时节省 144.75 MiB 并加快请求，关系记忆较 Full 少 3/32。重复区间仅描述本次单进程的时延重复。两档记忆区间均未通过冻结门槛，部署正式 Pareto 仍待独立确认。 [映射一致的资源数据](results/ghost-matched-130m-b32-v15/) · [同映射质量](results/state-quality-130m-v12/)

## batch 4 与权重预对齐

130M、FP32、64 Prefill ＋ 64 Decode。对逻辑宽度不变的物理投影在权重末尾预留对齐行，运行时返回有效输出视图。Native、Reordered Full、Compute90、Compute83 全部通过短请求与 Graph 验收。最快 Full 为 128.44 ms，Compute90 为 128.35 ms，Compute83 为 123.62 ms。Compute83 改善 3.75%，进程内热重复区间 [−6.44%,+12.58%]，小批延迟优势未稳定。保留 batch16 预对齐尝试的 Native 部分，完整 batch16 结果以已完成的原生路径报告为准。 [batch 4 原始数据](results/aligned-weight-130m-b4-retry-v8/) · [预对齐 batch 16 部分输出](results/aligned-weight-130m-b16-v8/)
