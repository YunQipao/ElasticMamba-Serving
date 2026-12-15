# Phase 14 复核入口

从[中文结论](SUMMARY_ZH.md)和[分阶段冻结](HYPOTHESES_AND_PREREGISTRATION.md)开始。D0–D3 是主实验与前置对照，D4 是达到门槛后的独立恢复诊断，D5–D8 是针对共同支持、基线强度、提示能力与位置混淆的补充检验。每次新增比较都只用新样本或冻结参照。相同文章和重复模型不得重复计数。未回填旧阶段。

## 无私有资产验证

从仓库根目录执行。分析端使用 Python 3.12 与 NumPy 2.3.5，干预单测还需要项目 PyTorch 和 tokenizers 环境。无需网络或 GPU 即可做前两项。

```sh
python -m elasticmamba.phase14_audit
python -m unittest discover -s tests -p 'test_phase14_stats.py'
python -m unittest discover -s tests -p 'test_phase14_interventions.py'
shasum -a 256 -c research/phase14/SHA256SUMS
```

[证据来源](evidence/lineage.json)提供冻结父树、每队列程序、协议、输入包和启动脚本的摘要。[执行账本](evidence/cost.json)逐臂列权重、排序、基、分词器、结果摘要和峰值。私有原始结果、检查点、输入篇章、内部路径和机器日志不在此目录。获授权的数值库可用下列命令重算。第一个命令使用临时文件夹比对公开统计，不改旧记录。第二个命令在全新路径生成汇总。

```sh
python -m elasticmamba.phase14_audit --private "$NUMERIC_ARCHIVE"
python -m elasticmamba.phase14_stats "$NUMERIC_ARCHIVE" "$NEW_RESULT_DIRECTORY"
```

## 已授权执行环境的复现实例

模型实现继承 phase5_reference、phase10_native 和 phase13_transfer。禁止 TF32，固定单组 Mamba-2 370M，冻结适配权重加载后合并 B/C。运行前按账本核验输入。例为主样本 P10 Native64。输出路径必须不存在。未传入模型输入时不启动任何实验。

```sh
python -m elasticmamba.phase14_pairs --model "$MAMBA370" --tokenizer "$TOKENIZER" \
  --basis "$BASIS" --order "$GHOST_ORDER" --layout native64 --saved "$P10_NATIVE64" \
  --role main_Pnative --mode main --fixture research/phase14/main352.json --output "$NEW_OUTPUT"
```

|实验|程序模块，前缀 elasticmamba.phase14_|配置和角色|
|---|---|---|
|D0/D1/D6|pairs|dev.json 与 main352、main192、main96。P 为 P10 11101 和64排序。B 与 S 为 B 配方 12101 与10101，默认谱坐标次序。W 为 B 12101 的 full128、bass96e128。orig 只载基础 Full，ghost 是未训切片，protected 使用配置给出的48层秩，其他 T3 为 native64|
|D2|articles、natural、controls|先用公开源和许可的历史标识库做排重，新 cases 文件只在原地使用。无排重库不能认定同一队列。panel 用 143201，含 random/entity|
|D4|rescue、direct|前者为失败的缓存拆分实现，后者从整段重算。cal 144101、测试144201、随机层144102、方向144202。完整轨迹只在设备内使用|
|D5|suffix|sdev.json、stest.json。按各自开发集重算温度|
|D7/D8|keys、stride|固定 147101 与 148101，配置在对应生成器。其他运行中传入的 dev.json 仅为通用命令占位，不决定这些任务的种子或样本量|

各模型的基、初始化、数据和可训练范围不同，配对以报告规定的同配方 Full 为准。样本数和种子在预注册内。数字库按队列分目录，角色 JSON 含数字，不含文本。下划线前缀的对应文件记录校验值和起止时刻，_summary.json 记录完成状态与最低空闲量。_failure.json 记录失败占用。原始输入与输出受限，因此对外可以核对聚合、程序与版本，无法仅凭仓库重建获准模型资产。

D9 对应 phase14_transfer_check，先在同一个新输出目录依次准备各组 check_Pfull、check_Bfull、check_Sfull 的同名 JSON，再运行相应学生。P 组测实体与随机键，B、S 组测颜色数字。每组只读取同族 Full 的标量能量单位。新程序通过可选参数复用整段重算。D4 运行时的源码快照与后来增加聚焦模式的版本分别以摘要绑定。

D8 初始生成器错误在新的冻结包中修正，最终可运行队列为 stridea、strideb。D7 按实测显存重设启动线后使用 keys1。原始历史中的未完成队列不参与估计，实际耗时仍计算。汇总程序只加载经角色与 SHA 校验的完成文件。
