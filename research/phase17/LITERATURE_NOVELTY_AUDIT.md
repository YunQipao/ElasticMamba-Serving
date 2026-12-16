# 截至 2026-12-16 的机制与代码核查

以论文方法段、公式、作者代码和框架合并记录分别判定。下列 arXiv 链接按预印本处理，除非另列正式会议信息。未独立查到录用或实现的条目不推断为拒稿或无代码。第三方接口的存在不代表原作者实验已复现。

## 碰撞矩阵

|问题|最接近的实质机制|对本项目的约束|
|---|---|---|
|A 衰减、B 读出|[DAMP](https://arxiv.org/html/2608.27513v1) 用量化能量和衰减持久性保护高风险通道。[STEPQuant](https://arxiv.org/html/2609.38169v1) 同时处理长期误差、键行贡献和二维幅值。[Low-Bit Recurrent States](https://arxiv.org/html/2609.30950v1) 将可观测 Gramian 与归一化范围用于位宽配置|用 a² 递推方差，再与 C 平方加权，已有数学先例。在 Mamba2 单头共享标量衰减，不能据此赋予状态列不同的遗忘率。|
|C 秩与位宽|[JoLT](https://arxiv.org/abs/2607.12550) 在同一字节约束下配置 Tucker 秩和量化残差位宽。[GEAR](https://arxiv.org/abs/2403.05527) 将 KV 量化、低秩残差和异常项共同编码|对象是 KV，未证明其误差模型能覆盖循环写回。但两个预算变量共同搜索已有先例。|
|D 更新方向、E 补偿|[Preserving Updates](https://arxiv.org/html/2610.15709v1) 的 LRB 在量化前分流更新，BDR 对足够大且反向的格点修正。[低差异抖动](https://arxiv.org/html/2609.39185v1) 以逐元素偏移的 Weyl 序列分散跨步误差|统计吞没、反向和自相关只算机制复核。随机偏移的本地版本不是原论文完整比较。|
|E/F 周期保存|[LeapQuant](https://arxiv.org/html/2609.38166v1) 在窗口内保存高精度更新并单独保护异常项。[ReplaySSM](https://arxiv.org/html/2610.13778v1) 固定锚点、缓存输入、重建刷新|每隔若干步做 FP32 往返只有数值模拟价值。必须计入缓冲、衰减、索引及重放算力。|
|G 分离读写|[ReplaySSM 作者代码](https://github.com/Johnny-Liou/ReplaySSM/tree/73a9592e9d8a2268620e8883a82f5cec7442ed36/low_precision) 对读取副本和递归锚点分别编码|低位读取并不免除 FP16 主副本。正式路径和可移植测试分开，见[实现审计](STATEQUANT_BASELINE_AUDIT.md)。|
|H 固定与动态低秩|[GHOST，ICML 2026](https://proceedings.mlr.press/v306/menezes26a.html) 以写读统计选坐标。[BASS v2](https://arxiv.org/html/2610.36617v2) 将平衡子空间、谱配额和检索保护区分。[SPARE](https://arxiv.org/html/2611.07552v1) 在紧凑状态内更新并补偿写入。[SinkState](https://arxiv.org/html/2611.14246v1) 利用在线低维集中特性|本地谱截断、原生恢复和分组位宽的简单组合缺少独立创新。SPAR-R 不能用任意保护层替代。|
|I 生命周期|[StateTier](https://arxiv.org/abs/2612.07603) 活跃 FP32、静止 INT8、共享内存池。[PrefixChain](https://arxiv.org/abs/2611.40264) 利用相邻状态增量和依赖淘汰。[稀疏前缀缓存](https://arxiv.org/abs/2605.05219) 研究检查点位置|冷、热分开或少存检查点已被直接覆盖。恢复后能否继续、重新 prefill 的真实代价都要测。|
|J 真正系统目标|上述框架同时约束几何、内存和吞吐。跨任务功能门槛加资源的整套实测仍有比较价值|新机制需要同预算优于现成内核和直接校准，筛菜单不能证明。|

## 作者、生产实现与适用架构

- [Quamba2，ICML 2025](https://proceedings.mlr.press/v267/chiang25a.html) 离线聚类排序 x 并对 B/C 分组。[源码](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py) 有专用投影、卷积与扫描依赖。项目[早期实测](../phase2/RESOURCE_PARETO.md) 130M W4A16 能加载，未过通用质量。它无法直接提供当前同权重 P10 370M INT4 状态的因果对照。保留隔离环境，未假装重跑。
- [STEPQuant 适配器](https://github.com/Dreamer-Toby/STEPQuant/blob/b9637967fe95ab1f8b85d756d229e850d4c4e78e/stepquant/adapters.py) 对 HF Delta 层进行替换，预钩子恢复、后钩子打包，不能直接换进现有 Mamba2 SSU。DAMP、LeapQuant、BDR/LRB 的第三方实现可核读，未核验全部作者训练或部署环境。相关预印本有可读方法正文，不以未安装等同于无全文。
- [vLLM 标准 ReplaySSM](https://github.com/vllm-project/vllm/pull/48018) 与 [FlashInfer 后端](https://github.com/vllm-project/vllm/pull/52506) 有合并记录。区分 [SPARE RFC](https://github.com/vllm-project/vllm/issues/69854) 和仍开放的 [Granite 实验实现](https://github.com/vllm-project/vllm/pull/69977)。[SGLang 的统一前缀缓存](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/unified_radix_cache.py) 需要共同考虑 KV 和递归状态，单请求缓存比例不能直接代替服务吞吐。
- [Mamba-3，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html) 的[指数梯形离散、复数相位和 MIMO](https://arxiv.org/html/2603.15569v1) 改变写入历史、旋转和读写宽度。[官方库](https://github.com/state-spaces/mamba) 与当前已验收版本分开。需要重推误差转移和计入前一写入，不能转用标量头实验排名。[IA-DeltaNet](https://arxiv.org/html/2611.34985v1) 在更新中引入过去键协方差近似以管理竞争，亦不具备相同标量转移。
- [RULER](https://github.com/NVIDIA/RULER) 的多针、多查询与 [BABILong](https://arxiv.org/html/2406.10149v1) 的事实和干扰背景启发距离控制。这里的派生诊断不计作官方榜单。

直接覆盖最高的候选是衰减保护、单纯秩位宽搜索、改舍入、窗口缓存和活跃/静止分层。最值得实测的空白是同训模型上固定短程排序与持续长文漂移能否给出相反的预算选择，以及更强的量化方法能否消除该反例。
