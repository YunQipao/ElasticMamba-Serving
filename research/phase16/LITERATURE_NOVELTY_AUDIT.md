# 创新性核验 · 2026-12-16

按状态的表示、写回频率、持久辅助量与推理所需信息比较。链接指向核查过的论文或实现。论文中的设备、结果和本轮实验分开记账。未定位到正式出版记录的条目按预印本处理。

## 绑定与检索

- [BindProbe 原入口](https://openreview.net/forum?id=IhsolEaSIb) 论坛和 PDF 均返回浏览器验证。可访问的[摘要及评审索引](https://acceptodds.com/papers/iclr2027-58174) 标注 ICLR 2027 在审。其合成记录和 KV 压缩实验区分项目不可访问与项目仍可访问却关联错误。足以否定把这一区分单列为首创。未核全文、无本地代码复现，不能推断它已覆盖本实验的匹配适配和递归写回。
- [In-Context Binding Capacity](https://arxiv.org/abs/2609.30634) 预印本，以负载曲线和相对机会水平的半衰点跨规模比较。单个负载、四问乘积或换任务提示不足以估计容量。此处选择相同历史的联合错误及真实干扰项作为较弱诊断。
- [Interference-Aware DeltaNet](https://arxiv.org/abs/2611.34985) 预印本，流数据中用历史键的二阶信息预条件化更新方向，分离生成误差的键和实际写入键。Delta 更新含状态依赖的矩阵修正，历史近正交条件与 Mamba 同头标量衰减不同。不能直接外推。

## 压缩及推理实现

- [GHOST，ICML 2026](https://proceedings.mlr.press/v306/menezes26a.html) 和[公开代码](https://github.com/Menezmic21/mamba2_ghost) 已有前向读写联合统计与结构化截断。本文仅用继承的 GHOST2 坐标及排序统计，另列基于谱的坐标近似。
- [BASS v2，11 月 8 日](https://arxiv.org/abs/2610.36617v2) 预印本，平衡写入与观测的子空间，SPAR 以谱分配层秩，SPAR-R 在校准中利用检索损失保护层。以既有 q_dt 截列验证，未完成官方最新版全流程复现。[SPARE](https://arxiv.org/abs/2611.07552) 的固定 PCA 基、分层分头分配及紧凑更新是另一个强参照。[SinkState](https://arxiv.org/abs/2611.14246) 使用缓冲更新和局部 SVD 自适应地保留子空间。两者均按预印本记录。
- [Quamba2，ICML 2025](https://proceedings.mlr.press/v267/chiang25a.html) 对 x 排序聚类，B/C 按组量化并重排权重，含权重、激活和实际执行联合优化。[代码](https://github.com/enyac-group/Quamba) 面向 Ampere 及更新硬件。本机计算环境未安装 Quamba，A100 架构本身并不足以证明不可用。本轮逐行 INT8 仅是缓存参照，官方配套权重、内核和质量比较 BLOCKED。
- [Nemotron 3 Super 技术报告 §4.3，表 9](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) 区分邻近舍入的相关偏差和随机舍入的方差，在代码任务同时检查准确率与生成长度，比较分块 INT16 和 FP16 随机舍入。Blackwell 具有专门的随机转换指令。A100 上用相邻浮点数软件采样，局部 RMS 变大无法推翻报告的长生成结论。
- [Low-Discrepancy Dither](https://arxiv.org/abs/2609.39185) 使用确定性黄金比例序列改变跨步舍入误差相关性。[Preserving Updates](https://arxiv.org/abs/2610.15709) 关注小更新被吞没和符号反向，引入有界定向舍入。均为预印本。[StateQuant 代码](https://github.com/HallerPatrick/StateQuant) 列出多种递归量化参考。本轮没有复现这些优化器，不能声称首次发现量化噪声相关性或首次实现无同形残差的保护。
- [GEAR](https://arxiv.org/abs/2403.05527) 采用低位量化、误差低秩修补和离群稀疏项。[JoLT](https://arxiv.org/abs/2607.12550) 自报 ICLR 2027 在审，在共享预算下做 Tucker 秩与旋转低位量化分配，另有直接消费因子的实现。KV 写入后通常无需每次向前反馈同一量化误差。分配问题已有先例，递归创新必须超过普通联合选择。

## ReplaySSM 实现交叉核对

[预印本](https://arxiv.org/abs/2610.13778) 与[作者实现和采用列表](https://github.com/Johnny-Liou/ReplaySSM) 使用检查点加有限窗口的输入，允许只算输出、周期刷新以及推测解码回退，并能将读取和更新精度分开。文中 H100、B300 工作点与本轮 A100 不同。作者分支的窗口参数、Triton 路径与生产上游须分别看。

- vLLM [标准路径](https://github.com/vllm-project/vllm/pull/48018)、[FlashInfer 后端](https://github.com/vllm-project/vllm/pull/52506)、[MTP 支持](https://github.com/vllm-project/vllm/pull/52928) 均显示 merged。后端验证记录有 H100。不能从 RFC 推断所有发行版可用。
- FlashInfer [Mamba checkpointing SSU 与环形缓冲](https://github.com/flashinfer-ai/flashinfer/pull/3975)、[GDN 推测解码](https://github.com/flashinfer-ai/flashinfer/pull/4081) 及 TensorRT-LLM [Mamba MTP](https://github.com/NVIDIA/TensorRT-LLM/pull/14203) 均已合并。[vLLM 配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/mamba.py) 中 SSD prefill 的 SM100/103 限制不可直接套到所有 decode 后端。执行环境缺这三套库，未验证指定适配检查点、A100 和各后端的组合。正式官方比较 BLOCKED。
- 本轮 L3 只在边界和每 16 次更新后舍入再恢复，没有输入环形缓冲，没有周期重算，也没有节约其间状态写入。只能作为舍入频率对照。

## 逐项查重结论

|方向|已有覆盖和未决问题|
|---|---|
|A 重要性选择|GHOST、BASS，已覆盖|
|B 低秩加量化|GEAR、JoLT 等已覆盖一般组合|
|C 非均匀秩和位宽|谱分配、SPARE、JoLT 已占据分配机制，未确认相同 Mamba 配方|
|D 衰减预测量化误差|线性递推展开直接得到，相关误差已受关注，单列公式无创新|
|E 低精度读取与高精度更新|ReplaySSM 已有|
|F 周期重放|ReplaySSM 已有|
|G 读取、传播、秩和位宽共同分配|尚未查到完全一致的端到端强证明。需要跨检查点的预测增量、同计算和同字节最优基线、消融和可部署路径|
|H 不增持久残差的保护|随机舍入、定向舍入及低差异抖动均为先例|

可独立检验的是校准时的递归误差能否改变决策并改善未见请求。单层读出相关性、同字节菜单及普通搜索均不足以成立。
