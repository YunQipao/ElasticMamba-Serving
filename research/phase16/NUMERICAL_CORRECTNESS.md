# 数值验收与等价性边界

沿用 [checkpoint_gate](../../elasticmamba/checkpoint_gate.py) 的逐元素 atol=.002、rtol=.0002 及整张量相对 L2 ≤2×10⁻⁵，二者同时满足。TF32 关闭。每次常规抽检包含一份末位全词表 logits 及 48 层各一份 Conv、SSM 终态。它不证明所有输入均通过。

- [主实验回执](evidence/gates.json) 为比较数、失败数、最大绝对差、最大相对 L2、logits 通过标记。主实验第一批颜色 Full32、Native64、BASS64 分别 97 项，整段参考相比逐词元均通过，最大相对差 2.91e−6、4.23e−6、1.35e−6。三者 Graph 对 Eager 逐项一致。每步 Full16 Graph 与同精度 Eager 也通过。确认的是该实现的一致性，不要求有意量化的状态与 FP32 逐值相同。
- 每个问题、候选、交换方向拥有独立行。引擎预热和捕获后从原始缓存重新初始化。母缓存不作为后续更新输入。半精度写回按真实 dtype 存储，当前步读取在舍入前完成。[前阶段独立分支](../phase15/NUMERICAL_CORRECTNESS.md) 的 A→B→A 门禁仍只对应旧路径。
- [失败的序列扫描](evidence/failed_scan.json) 是加速实验的反例。Triton 批量实现的颜色 FP32 与整段后缀参考 97 项有 1 项失败，最大相对 L2 2.00284e−5，图路径末位比较约 4.22e−5。12 个域与精度组相对逐步引擎共 9 个未过。算术差异叠加低精度格点效应，保留其代码和失败结果并排除其质量与计时。
- [恒等式 CPU 测试](evidence/cpu.json) 同时要求漏掉舍入项的负对照失败。真实局部读取的测试与端到端门禁分开。终端干预 32 步第 0 批虽通过逐元素，但相对 L2 2.15423e−5，整批两篇不计入有效样本。其余 15 批通过，两条未改通道在 16 批均完全一致。
- FP32 加 BF16 缓存读写可以做近似质量筛查。历史 BF16 模型计算未通过验收仍为 BLOCKED。Nsight HBM/L2 计数访问限制未解除，未推算计数。无跨设备泛化主张。

## 安装版本的算子复验

[官方算子复验](evidence/official.json)。执行端 mamba_ssm 2.3.2.post1 的 selective_state_update。第一次传默认空 dt_bias 时版本内部 tie_hdim 无条件取 stride 导致 AttributeError，保留中断。受控修正为传入广播零偏置和零 D，外部已对 dt 做偏置与 softplus，并在返回后加真实 D。重跑 8 批 776 项 FP32 末位 logits 及 Conv/SSM 比较，全部通过，最大相对 L2 4.84e−6。每域主库前 8 族，FP32/FP16/BF16 三种持久状态的单问均为颜色 90.625%、数字 93.75%。这仅复验该官方 SSU 算子，非 Quamba2、ReplaySSM 或全模型低精度验收。
