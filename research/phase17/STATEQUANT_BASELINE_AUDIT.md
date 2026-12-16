# StateQuant 与 ReplaySSM 实装审计

## 直接执行了什么

[StateQuant 源码快照](https://github.com/HallerPatrick/StateQuant/tree/71d6db63fa5d330dc21c296764c133f47ca20929) 属第三方项目。以 GitHub tree 的对象 ID 逐文件核对 src/statequant 和 tests/test_mamba2.py，单独打包传输，服务端对冻结输入核验 SHA-256。通过每个作业私有的 Python 路径加载，不替换主环境。Mamba2 的 [状态类](https://github.com/HallerPatrick/StateQuant/blob/71d6db63fa5d330dc21c296764c133f47ca20929/src/statequant/kernels/mamba2.py)、[Triton 核](https://github.com/HallerPatrick/StateQuant/blob/71d6db63fa5d330dc21c296764c133f47ca20929/src/statequant/kernels/_mamba2_triton.py) 与 [上游测试](https://github.com/HallerPatrick/StateQuant/blob/71d6db63fa5d330dc21c296764c133f47ca20929/tests/test_mamba2.py) 直接调用。没有运行 vLLM 插件。GDN、KDA 的状态更新和 hook 不能替换为本实验的标量衰减式。

第一关用上游 run_decode，批 2、8 头、2 组、128×64，40 步，缓冲 8 位。相对误差是逐步输出相对范数的最大值。四个配置均无 K/U 缓冲值翻转。以下不同编码和 scale 为各次折叠的计数之和。

|位宽|窗口|最大相对差|不同编码|不同 scale|
|---|---:|---:|---:|---:|
|4|1|2.34e−7|0|8|
|4|8|2.55e−7|0|1|
|8|1|2.27e−7|1|2|
|8|8|2.35e−7|0|0|

参考测试在各步将缓冲、各次折叠将编码对齐后继续，不能从这个测试宣称独立长轨迹逐位一致。[原始回执](evidence/upstream.json) 包含各次折叠差值。全模型测试不在步间对齐，以实际输出判断漂移。

第二关将同一 Packed 模型的投影、卷积、门、归一化及输出保留。以每层 FP32 扫描终态初始化 PackedMamba2State，调用 step 时传当前 u、未变换的 dt、B/C、A、D 和偏置，启用 softplus。每 1 或 8 步折叠。SQ48 表示 4 位 8 步，SQ81 表示 8 位 1 步。独立算出所有底层 storage，包含临时输出常驻槽和索引，分项顺序是 Conv、S、SC、KB、UB、KBS、UBS、GB、GCUR、NPTR、O。SQ48 仅 S 是 6,291,456 字节，整个会话分配为 10,162,944 字节。O 是分配后保留的 393,216 字节工作槽，不属于恢复记忆所需的最小信息，仍计费。m=1 也有缓冲编码，不能把它当成完全相同的逐行量化。

## ReplaySSM 的两条实现

1. [作者独立精度目录](https://github.com/Johnny-Liou/ReplaySSM/tree/73a9592e9d8a2268620e8883a82f5cec7442ed36/low_precision) 的 README、requirements、FP16 和 FP8 代码与测试已读取。目标 B300 SM103，窗口 16，使用 Blackwell 的随机 FP16 转换、CuTe DSL 和 CUDA 13 组件。本机实验卡为 SM80，环境缺对应 DSL。这条路径 BLOCKED，不尝试用缺指令的卡报告吞吐。
2. [作者标准 Mamba2 Triton 核](https://github.com/Johnny-Liou/ReplaySSM/blob/73a9592e9d8a2268620e8883a82f5cec7442ed36/vllm/model_executor/layers/mamba/ops/selective_state_update_replayssm_output_only.py) 的独立适配实际运行。由[生成器](../../elasticmamba/phase17_replay.py) 核验三个源文件，替换 vLLM 平台依赖、设备上下文与空块常量，保留原计算体、非 Blackwell 配置与上游 softplus。没有空块或随机指令分支。48 步随机输入，逐步读出及 3 次刷新后状态共 51 项通过旧门禁，最大相对 L2 6.04e−7。完整模型 RP 用半精度锚点、FP32 输入环、每层写指针及临时 BC，合计 33,721,536 字节。它没有读写双副本，不能代表 B300 低精度内核。逐层索引推进、批量调度和生产框架优化有差异。

加载与计算的证据分别见 [实现](../../elasticmamba/phase17_engine.py)、[门禁](evidence/gates.json)、[成本](evidence/cost.json) 和[输入摘要](evidence/lineage.json)。作者版 Quamba2、STEPQuant 兼容性及其他更新方法见[相关工作](LITERATURE_NOVELTY_AUDIT.md)。
