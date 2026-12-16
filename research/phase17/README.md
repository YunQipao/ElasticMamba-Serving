# ElasticMamba Phase 17

[结论](SUMMARY_ZH.md) · [预注册](PREREGISTRATION.md) · [文献与实现](LITERATURE_NOVELTY_AUDIT.md) · [低位矩阵](LOW_BIT_BASELINE_MATRIX.md) · [前沿](COMPRESSION_FRONTIER.md) · [论文选择](PAPER_BRANCH_DECISION.md)

## 继承与审计

基线 40eee5a4817b00899297e7e7d45c019bd755c13a，独立 research/phase17。两端核对 Phase 16 的 Git bundle、压缩源码和 51 项校验。重新按字节读取 2,447 个历史文件，解析可用 JSON/CSV，索引报告、源码和[论文](../../paper/main.md)，与已有清单比对无哈希漂移。这是程序化全量核查和重点证据复读，未逐份人工审阅私有日志，也未重跑全部旧实验。

- [10](../phase10/QUALITY_RESOURCE_PARETO.md)、[11](../phase11/INDEPENDENT_QA_CONFIRMATION.md)、[12](../phase12/PAPER_READINESS.md) 的专项 QA、非均匀分配负例、适配遗忘与种子不确定性保留。旧计时没有转到本轮。
- [13](../phase13/NEGATIVE_RESULTS.md)、[14](../phase14/MATCHED_MARGIN_RESULTS.md)、[15](../phase15/NUMERICAL_CORRECTNESS.md) 的干预、天花板、分差支持和绑定特异性限制保留。
- [16](../phase16/README.md) 的三槽载荷、行为残差、终端预测 FAIL、Triton 并行扫描 FAIL、资源中止与低精度跨路径失败保留。原生精度结果不改写此前历史。实际运行以[作业源码摘要](evidence/lineage.json)为准，后续提交的入口兼容多种模式。精确复跑用对应冻结包。

## 复现

[执行与依赖版本](evidence/versions.json)使用已有独立 Python 环境，PyTorch 2.7.0a0、CUDA 12.8、Triton 3.3.1，A100 40 GiB。模型、适配、分词器、旧库代码和受限派生数据由实验员在授权环境提供。校验[权重和任务索引](evidence/cost.json)及[数据版本](evidence/data.json)。原始 token、机器日志和模型文件不进入 Git。公开源文件锁定方式见[第三方审计](STATEQUANT_BASELINE_AUDIT.md)。StateQuant 从对应快照 src 和 tests 导入。标准 ReplaySSM 从同一作者快照的 vllm/model_executor/layers/mamba/ops 目录取 mamba_ssm.py、replayssm_config.py、selective_state_update_replayssm_output_only.py，加文件名前缀 ReplaySSM_ 放入 RP_RAW，适配文件只生成到隔离目录。

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRITON_F32_DEFAULT=ieee
python3 -B -m elasticmamba.phase17_replay "$RP_RAW" "$NEW/rp.py"
export PYTHONPATH="$NEW:$STATEQUANT/src:$STATEQUANT/tests"
python3 -B -m elasticmamba.phase17_run --model "$MODEL370" --basis "$BASES" \
  --tokenizer "$TOKENIZER" --history "$PACKED_SRC" --layout full64 --order "$GHOST64" \
  --saved "$P10_FULL" --mode confirm --role confirm_Pfull --output "$NEW/confirm_Pfull.json"
```

角色由 mode、下划线及模型名组成。Pfull、Pnative、Pbass 对应 full64、native64、bass64，P10 seed 11101 step 2732，均用相同 GHOST2 统计文件，full64 的实际秩是 128。N 组改用 15101 step 680。Bnative、Bbass 用 native96、bass96，12101 step 2732，省略 order。文件已存在会拒绝覆盖。

|入口 elasticmamba.phase17_…|模式与附加参数|
|---|---|
|sq / rptest / checks|suite / rp / guards，分别为第三方单元、标准重放和模型级回归|
|run|dev、screen、legacy、confirm、rep、menu、window、row、floor，批次和事实种子在源码中|
|text|trial、wiki、long、ablate、extension、tight、rplong，使用模型同级 assets 下的 data/hf 中 WikiText Arrow|
|error / tail / focus|diag、tail、focus，同上。I/O 只输出脱敏聚合、文章序号和哈希|
|delay|delay，同文固定末段。Pfull / Pnative / Nfull / Nnative|
|turns|turns，自生成第一问，171701|
|tasks|cap、distance、tasks，fixture 指向 Phase 8 tokens.json，arm 指向 Phase 15 cases.json。原始生成留在执行端|
|menu|mix，arm 指向 evidence/choices.json，仅用开发文章前三十二次写回选层|
|pause|pause，条件成立后仅 Pfull|
|bench|time1、time2、time3，非竞争窗口，计时独立于诊断。|

仅从已授权的私有数值目录重建公开聚合。目录结构是队列名/角色.json，相邻保留 Phase 16 的受限数值归档。校验工具无需 GPU 或 NumPy。

```bash
python3 -B -m elasticmamba.phase17_report "$NUMERIC_ROOT"
python3 -B -m elasticmamba.phase17_verify
shasum -a 256 -c research/phase17/SHA256SUMS
```

发布清单不含自身，最终提交 ID 与传输回执在本地交付目录外层，避免自引用。原始分数、失败回执及冻结源码与脱敏派生表分开保存。

## 实际执行开销

[成本账本](evidence/cost.json)记录每个作业模式、checkpoint、基础模型、输入摘要、退出码、显存和进程秒数。[源码账本](evidence/lineage.json)记录冻结源码文件与输入的 SHA-256。26 个队列，69 次进程启动，66 份成功回执，3 次显存保护中止共 225 秒，原任务在 catch 以同协议完成。累计 10,412 进程秒（2.892 GPU 进程小时），有本项目进程的时间并集 5,587 秒，首尾跨度 5,984 秒，最多同时 4 个。按进程外层时间计费，包含载入及 JIT，不是独占算力。独立计时 1,454 秒。没有新增模型训练或大型权重下载。CPU 校验、公开源码准备和同步不计入 GPU 进程小时，未记录独立完整 CPU 工时。

执行端复核 144 个冻结包组件与结果文件，另核模型及输入摘要。活跃监控使用显存准入、间隔轮询和本任务保护中止。中断后提升准入门槛，未做手动清场。发生异常的旧队列在账本中保留 finished=false，不能视为仍在执行。详见[负结果](NEGATIVE_RESULTS.md)。

[自然生成与连续提问](GENERATION_TERMINATION_ANALYSIS.md) · [更新误差](RECURRENT_UPDATE_ERROR.md) · [同路径性能与暂停](SYSTEM_PROFILING.md) · [数值验收](NUMERICAL_CORRECTNESS.md) · [后续建议](NEXT_STEPS.md)。
