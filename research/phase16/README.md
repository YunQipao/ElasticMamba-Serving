# ElasticMamba · Phase 16

[中文总结](SUMMARY_ZH.md) · [预注册](PREREGISTRATION.md) · [文献](LITERATURE_NOVELTY_AUDIT.md) · [数值验收](NUMERICAL_CORRECTNESS.md) · [决策](PAPER_BRANCH_DECISION.md)

## 复核范围

基于 37a8ac881b0a5dc14b153e82ef65b64d08312c85 新增。继承 [Phase 15](../phase15/README.md)、[原论文](../../paper/main.md) 及 Phase 10–14。历史盘点对 2116 个文件按字节读取、哈希，对 JSON/CSV 解析，对文本、脚本索引限制与失败记录。历史索引覆盖的文件无缺失或哈希漂移。该盘点不表示逐个重跑或人工复核了所有私有日志。关键继承边界如下。

|阶段|对本轮的约束|
|---|---|
|[10](../phase10/QUALITY_RESOURCE_PARETO.md) / [11](../phase11/INDEPENDENT_QA_CONFIRMATION.md)|96 的专项质量与同训旋转的实际计时有条件成立。不能移用到新引擎、不同精度和通用语言。|
|[12](../phase12/PAPER_READINESS.md)|适配 Full 也会遗忘。匹配范围、种子和任务不能互换。|
|[13](../phase13/NEGATIVE_RESULTS.md)|四层稀疏监督未建立独立优势。普通监督存在天花板。|
|[14](../phase14/MATCHED_MARGIN_RESULTS.md)|匹配困难，保留严格卡尺、关系反例和分块干预失败。|
|[15](../phase15/RANK_AND_PRECISION.md)|一次保存时的字节与得分是复核对象。已见项对未见项过易，读取恢复没有证明压缩特异性。|

## 运行

在已有授权的冻结环境中从项目根执行。Python、Torch 2.7.0a0、CUDA 12.8、A100、TF32 关闭。主目录仅有代码和聚合结果。环境变量由本地实验员指向已核验的执行端资产，不能公开原文、原始 ID、训练文件、机器日志或地址。使用 `evidence/cost.json` 核对基础模型、分词器、基、排序和适配 SHA。所有命令使用全新输出文件名，已有输出会触发拒绝写入。

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRITON_F32_DEFAULT=ieee
python3 -B -m elasticmamba.phase16_verify
python3 -B -m elasticmamba.phase16_checks
# Example with the matched Full arm
python3 -B -m elasticmamba.phase16_run --model "$MODEL370" --basis "$BASES" \
  --tokenizer "$TOKENIZER" --layout full64 --order "$GHOST64" \
  --saved "$P10_FULL" --mode main --role main_Pfull --output "$NEW/main_Pfull.json"
```

Pfull、Pnative、Pbass 分别传 full64、native64、bass64，P10 seed 11101 step 2732，均用相同 GHOST2 排序文件，full64 实体秩为 128。Bnative、Bbass 对应 native96、bass96，B seed 12101 step 2732，不传 order。orig 不传 saved、order，layout full。native112/96 按谱坐标近似直接截断，ghost 为 native64 加 order。post112/96/64 用 postbass 且 steps 指定目标秩。Frozen post 屏幕均不传 saved。

|模块 phase16_…|mode 和额外输入|
|---|---|
|behavior|dev/devb3/devb4 原提示，fix0 单次修正，fix/fixb3/fixb4 开发，a256/a256b3 测试，b 后数字为全层输出投影行对称量化位数，仍用 FP32 运算|
|run|pilot、old、main、axis、post、long。主实验引擎在 core。早期 pilot 每域每种编码均验收，缩减复测次数后的精确冻结版本以 lineage 为准|
|control|ctrl，A 的同题 L2 子集|
|trace / terminal|对应 mode，fixture 为授权的 Phase 8 tokens.json|
|text|text，fixture 同上，history 为 Phase 15 cases.json，生成序列留在执行端|
|official|op，mamba_ssm 的 SSU 局部替换|
|scan|audit，仅保留负面审计。禁止混入主证据|
|profile|bench，仅供参考引擎开销核算|

`role` 传 mode 加下划线及模型名。运行清单见 [cost](evidence/cost.json)，queue 是私有数值文件父目录名，严格复现实验用 [lineage](evidence/lineage.json) 所列对应冻结包，原始归档在授权环境。冷启动和可用显存由环境决定。脱敏数值从私有目录重新生成聚合结果可用下列命令。

```bash
python3 -B -m elasticmamba.phase16_stats "$NUMERIC_ROOT"
python3 -B -m elasticmamba.phase16_secondary "$NUMERIC_ROOT"
python3 -B -m elasticmamba.phase16_figures
python3 -B -m elasticmamba.phase16_verify
```

`NUMERIC_ROOT` 仅指已核准的数值记录。运行时 SHA 按原文件字节校验，浮点库版本可能影响重新统计的末位。不要把重算覆盖到原始归档。

Packed 附加复验用 phase16_packed，history 设为只读的 State Debt src 目录。mode packed 为原 FP32，mixed 为 Full 拆分卷积缓存及 FP16 状态，输入权重不变。依赖加载与算子版本见分项回执。区分参考三槽、Packed 四槽及用一次完整序列扫描模拟舍入的失败实现。

## 证据账本

[27 个冻结队列](evidence/lineage.json)共 57 个成功数值输出、另有中断与未准入记录。执行端和分析端比对 81 个输入/源码/运行包及 57 份数值 SHA-256。峰值、运行秒、资源准入和重试在 [cost](evidence/cost.json)。初始 12 GPU 进程小时为总上限，实用 2.72。自动化输出不含实际运行地址。初轮失败、重试与中间版本各保留独立冻结标签，不从新代码推测旧结果。

最终计时的 mode 为 timed、halftimed 和额外 stateonly，分别对应 Packed FP32、SSM/BC FP16、仅 SSM FP16，原 packed 和 mixed 是首次跳过计时的运行。三槽另用 bench。Packed 按 CPU 同步计时，混合状态须检查本路径探针。计时包 pack2 与 bench 的驱动抽样仅出现 0 或 1 个计算进程。pack3 仅有进程内开始和各批量后检查，无额外外部采样回执。所有运行中未要求清空其他用户进程。

补充表重建先运行 `python3 -B -m elasticmamba.phase16_packed_stats "$NUMERIC_ROOT"`，再运行 `python3 -B -m elasticmamba.phase16_cost_tables`。源码版本与哈希对应冻结包中的实际文件。未发布原始试题、模型、机器日志和请求级分数。
