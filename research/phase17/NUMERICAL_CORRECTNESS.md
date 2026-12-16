# 数值、布局与分支隔离

[回归程序](../../elasticmamba/phase17_checks.py) · [回执](evidence/regression.json) · [同路径结果](evidence/gates.json) · [跨路径复核](evidence/legacy.json)

1. FP32 门禁沿用 [checkpoint_gate](../../elasticmamba/checkpoint_gate.py)，逐元素 atol 0.002、rtol 0.0002 且整体相对 L2 ≤2e−5。TF32 matmul 关闭。每个主要 Packed 实验检查 17/12、37/29 两组总长和切分，比较真实 checkpoint 的前缀、逐步 logits 和全部层缓存，原生再对物理模型。故意改变存储格式后的近似损失另行评价。
2. 同一路径先预热和捕图、重新 prefill，再比较逐步 Eager 与 Graph。每次重新加载历史，比对所有步 logits 与最终各槽，另做第二次重置回放。质量默认抽检 12 步，正式计时抽检 33 步，覆盖 8 和 16 步刷新。严格相等检查包含 StateQuant 的窗口和中间输出槽。只对覆盖的形状作结论。
3. 新增批内同前缀不同后续、复制行和替换一行的独立性测试。FP32、FP16、BF16、INT4、INT8、SQ48、SQ88g、RP 八组在抽检上均有重复行相同、同伴改变不污染其他行、被改变行确实改变。仿射 2 位、4 位、8 位、E4M3FN 打包解包与独立数值网格比对通过。2 位有偏移和比例，4 位在实际载荷里用每字节两个码。这些测试未证明跨设备或任意请求迁移正确。
4. 同模型四槽 Conv 和相同 SSU，物理 FP16/BF16 状态与逐步显式转换后放回 FP32 的校验路径逐值相等。三种格式各 24 个 logits 和 96 个缓存对比，失败均为 0。未见此路径的读写逻辑错误。只在校验时保留高精度副本。
5. 旧三槽与四槽 FP32 前八族的两域最大相对差 ≤9.54e−6。Full FP16 分别 1.53e−4 和 1.48e−4，超过旧阈值。保留 **FAIL**。本轮四槽连 B/C 卷积也为 FP32，旧三槽 B/C 为半精度，还有扫描和求和顺序差异，不能只归因于槽数。无排序翻转不构成数值通过。未改写 [Phase 16 失败](../phase16/NEGATIVE_RESULTS.md)。未把三槽质量转给四槽计时。
6. [上游内核](STATEQUANT_BASELINE_AUDIT.md) 另设参考。StateQuant 参考存在微小编码差，跨进程同文漂移有记录。同路径门禁不代表低位与未压缩等价。BF16 **存储**实验不解除整模型 BF16 运算 BLOCKED，Nsight 计数亦未解除。
