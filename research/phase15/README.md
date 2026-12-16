# Phase 15 · 独立执行与复核

[摘要](SUMMARY_ZH.md) · [冻结规则](PREREGISTRATION.md) · [统计表](evidence/behavior.md) · [GPU 账本](evidence/cost.json) · [冻结清单](evidence/lineage.json)

基线 Git 880594f05bb6ab3aa0e8d79a66b14dbb67d18429，树 b9dd80c7674405cc69d0c65882fdcb827004aac7。在独立 research/phase15 工作树开发。对 Phase 10–14 可用归档复核 1,735 份哈希，含 1,512 JSON、2 CSV、98 Markdown、123 Python，读取可用索引和历史数值，重点复核 Phase 14 统计与 Phase 12 稿。不是对每个历史训练步骤的重跑或全部私有原文的跨机归档。未改历史树。[Phase 12 结论](../phase12/PAPER_READINESS.md)和[历史稿](../../paper/main.md)不被本轮替换。

## 环境和不可混用的输入

实验端 A100 40GB，Python 3.12.3、PyTorch 2.7.0a0、CUDA 12.8、tokenizers 0.22.2。统计 Python 3.12、NumPy 2.3.5。本目录中的 SHA256SUMS 以仓库根为基准。可离线运行如下命令。

```bash
shasum -a 256 -c research/phase15/SHA256SUMS
python -m elasticmamba.phase15_verify
python -m elasticmamba.phase15_checks --tokenizer "$NEOX"
```

后三部分需要获准输入。NEOX 指 GPT-NeoX-20B tokenizer.json，M 指 Mamba2-370m 的 config.json 与 pytorch_model.bin 所在目录，Q 指同款每层 q_dt 基，G 为 64 维 GHOST2 统计置换 JSON，BANK8 和 BANK9 是冻结 token 训练库和 QA 夹具。对 130M 必须同时切换模型与基。均以账本摘要核验。不要把权重、原题、模型输出文本、运行器路径或机器日志放进 Git。下列命令在独立、空输出目录执行。服务器运行包按上传时刻冻结，代码文件摘要见 lineage。针对测试中断仅原样重跑，不挪用另一模型。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRITON_F32_DEFAULT=ieee
D=research/phase15
python -m elasticmamba.phase11_recovery --model "$M" --basis "$Q" --order "$G" --tokenizer "$NEOX" --history "$BANK8" --fixture "$BANK9" --output "$TRAIN" --runs P10:native64:15101:680:ordinary
```

分别以 full64、bass64 代替 native64。P10 继承普通恢复和按序列采样的合成重放，名称不代表实际监督占比恰为 10%。full64 表示适配 64 对行而保留 128 状态，bass64 在宽卷积后转至 64。每次载入执行参数名集合校验和 merge_bc。L/N/P 分别选 11101-680、15101-680、11101-2732。B 组使用 12101-2732 和布局 full96/native96/bass96，无 G 置换参数。无训练组 orig 用 full，nativeK 不传 order 为谱坐标，postK 为 postbass 并设 steps K，ghost 用 native64 和 G，不传 saved。H 前缀为 130M。历史检查点应按实际 SHA 配对。

```bash
python -m elasticmamba.phase15_binding --model "$M" --basis "$Q" --order "$G" --tokenizer "$NEOX" --saved "$P_NATIVE" --layout native64 --role main_Pnative --mode main --fixture "$D/main.json" --output "$OUT/main_Pnative.json"
python -m elasticmamba.phase15_delta --model "$GDN" --output "$OUT/cross_gdn.json"
```

同一命令形式用于 dev、panel、extra，替换 mode、夹具名称和输出文件前缀。模块 phase15_paths 先用 path 模式采集三臂，再以 edit 模式和 path_Pfull.json 作为 fixture。phase15_precision 使用 boundary 模式，phase15_load 使用 load 模式。两个模块不读 fixture。每条命令以独立进程运行。

```bash
python -m elasticmamba.phase15_articles --tokenizer "$NEOX" --archive "$DROP_ZIP" --fin "$FINQA" --banks "$BANK8" "$BANK9" "${P12_BANKS[@]}" "$P14_CASES" --output "$OUT/cases.json"
```

phase15_external 用 nat 模式，phase15_controls 用 controls 模式，夹具为 cases.json。FinQA 为 [官方 test.json](https://github.com/czyssrs/FinQA/blob/main/dataset/test.json)，DROP 为[发布压缩包](https://allenai.org/data/drop)训练文件。题库、生成 ID 和数值 JSON 按运行分开存放。四问顺序 A1 B1 A2 B2。两列原始数值为完整候选的平均对数概率，正项依次 0、1、1、0，另两列是未出现的干扰项。greedy 的 −1 表示生成不在候选中。主表 T1/T2 各两问排在四问之后。inverse 使用两个词元实体键，兼容原始字段 length 记录经理名长度的差别。

## 结果重建

RAW 指获准的数值根，下一层按运行目录分组，文件名为 模式_角色.json。每个成功结果只留一份，失败的启动不拼接部分输出。以下可对临时副本重建，制表程序固定读取当前工作树的 evidence。逐例只在受控环境，提交中的 JSON 均为统计量、曲线和哈希。

```bash
for module in stats effects controls_stats load_stats
do
  python -m "elasticmamba.phase15_${module}" "$RAW" "$D/evidence"
done
python -m elasticmamba.phase15_tables
```

执行端保留完整检查点、冻结源码包、题库、轨迹、逐例 JSON、未汇总生成、训练日志和失败记录。仅回收经过字段过滤的数值到本地工作树外，并在两端核验。源代码和脱敏结果按完整独立 Git 分支交付，完成后另存最终 commit 与核验回执，避免文件自引用。
