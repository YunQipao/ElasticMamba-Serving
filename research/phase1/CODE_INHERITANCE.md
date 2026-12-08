# 代码继承与来源

elasticMamba 公共 HEAD 为 3f155f04a589db9466796167e7bbc5785f6477b6。State Debt 本机审计 HEAD 为 c9f936180e2f6d8bb8734b3ff6cc8fe0de0866f2，公共 HEAD 为 5e55dbdf2adf9635aeb805336bc555c4e9aff6fe。Phase 3I 主封存提交为 c8937c3，后两次收尾补充新方向与结论边界。两旧仓库根目录未发现通用 LICENSE，State Debt 保留 Mamba、MatMamba、ReplaySSM 第三方许可。新项目用独立源码实现已核查的结构映射，现有 CUDA 模块逐文件核实来源及适用许可证后才适合并入公开代码。本轮保留来源映射及实验范围。

|来源文件|目标|验收分级与限制|
|---|---|---|
|elasticMamba elastic_mamba1_block.py、phase{1,3,4,10}*.py|Mamba1 通道对照|已有固定结构基础，CUDA incremental 要复验|
|elasticMamba mamba2_permutation_utils.py、elastic_mamba2_head_block.py、phase12* / phase21*，以及 State Debt src/ 下同名文件|elasticmamba/reference.py|继承 Head 依赖、组与缓存。旧 HEAD 和 State Debt 保留的 M1 未提交 patch 分别溯源|
|elasticMamba elastic_mamba2_subhead_block.py、phase17*–phase20*|Intra-head 对照|部分通过，完整重排有阈值失败，旧执行较慢|
|elasticMamba phase13*–phase16*，以及 State Debt src/allocation.py、research/phase3e/{importance,derive_mappings,gradient_depth}.py|elasticmamba/planning.py 和待接入校准|已有 Gradient/Joint 及 Anchor 配方。旧 Phase16 数据有重叠，部分 Gradient 只保留序数。新 planner 使用固定边际分数、同锚点的整数分配|
|State Debt src/phase3b0r_packed.py、research/phase3e/{shared_layout,shared_performance}.py、research/phase3f/{hot_layout,execution}.py|CUDA 候选|物理与 Packed 有条件通过。Shared83 有拒绝和慢路径，Hot-tier 需计副本和 Graph|
|State Debt research/phase3d/{training,train_static}.py、research/phase3e/{training_gate,train_static,audit_data}.py、research/phase3f/{train,audit_data,gradient_ladder}.py|LoRA/KD 管线与隔离规则|固定配置小预算训练可继承，完整跨块梯度与部分 BF16 未通过|
|State Debt research/phase3e/ghost_control.py、research/phase3g/{state_runtime,ghost2_calibrate,spar_probe}.py、research/phase3h/h_runtime.py|物理 State 基线|区分 GHOST2/BASS/SPAR-R/固定保护层。持久紧凑表示已测，scan 工作区仍满秩|
|State Debt src/{scan_precision,ssd_precision_cuda}.py、research/phase3e/bf16_gate.py，以及 elasticMamba phase24_mamba2_state_reconstruction_eval.py、State Debt COST_ANALYSIS.md|Graph、FP32/IEEE、INT8|历史 FP32 限环境。INT8 checkpoint codec 含 scale 与反量化，质量验证有限。历史 INT4 使用 INT8 容器|
|State Debt research/phase3i/{audit_data,istats,verify_evidence,sync_manifest}.py|数据、统计、原始证据|用其设计做独立确认，原确认 bank 保留历史用途|

## 历史结论与负证据

|阶段|证据与适用范围|来源|
|---|---|---|
|3A|A0 20/20。H1 部分成立，H2 两个冻结模型达预设效应|PHASE3A_RESULTS.md|
|3B0/3B0R|完整 gap 重算可恢复 Full。Packed/静态物理提供系统基线。窄路径开销下新恢复算法 NO-GO|PHASE3B0_RESULTS.md、PHASE3B0R_RESULTS.md|
|3C|动态、Random 及路径限制。16 会话 offload/INT8 可作成本参照。旧合成池与单输入量化验证的范围有限|research/phase3c/{EXPLORATION_RESULTS,EFFICIENCY_BOUNDARY,RESEARCH_PIVOT}.md|
|3D|KD 恢复约 86% 语言损失缺口，召回 17/64 对 Full 50/64。batch16 静态约 6% 提速未达质量|research/phase3d/{QUALITY_RECOVERY_RESULTS,RESOURCE_PARETO,D2_STOP_DECISION}.md|
|3E|查询排序有部分功能差异，混合恢复部分颜色，语言差仍约 .55。Shared 验证参数共驻表示|research/phase3e/{NEXT_RESEARCH_PLAN,NUMERICAL_VALIDATION,SHARED_LAYOUT_ANALYSIS}.md|
|3F|Shared83 新门禁 relative L2=2.000865e−5，被原 2e−5 阈值拒绝。强混合后结构增量缺乏普遍证据|research/phase3f/{QUALITY_CLOSURE,STRUCTURE_TRAINING_BOUNDARY,SHARED_EXECUTION_VALIDATION}.md|
|3G|BASS96 对同 13.5 MiB SSM core 的 Head18 更保语言，联合质量未达标。SPAR padding128。两 seed 数字结果仅有限互补|research/phase3g/{RESULTS_SUMMARY,RESOURCE_PARETO}.md|
|3H|即时路径保护减少两个尺度受控历史偏移。固定 sparfull-112 通过历史联合质量并节省持久缓存 12.06%，公平 Full 更快|research/phase3h/{RESULTS_SUMMARY,COMPACT_STATE_VALIDATION,RESOURCE_PARETO}.md|
|3I|预注册质量匹配恢复 NO-GO。D0 改变完整路径保护的比较对象。370M 按规则未运行。机制 Oracle 相对已知配置均值未确认实质收益|research/phase3i/{STOP_DECISION,QUALITY_MATCHED_TRAJECTORY_RESULTS,FUNCTIONAL_VALIDATION}.md、research/closeout-and-pivot/PHASE3I_LIMITATIONS.md|

历史失败及原始封存结果留存原项目。动态证据限定各自的估计对象，固定请求档位需要独立验证。

## 本轮实际迁移

|来源|目标|校验与许可|
|---|---|---|
|State Debt src/ssd_precision_cuda.py|elasticmamba/inherited/ssd_precision_cuda.py|逐字节保留，原 SHA-256 909ae12d64cc4e23a0da8fd2d68a6ef7bbf325393f0cea669fd600f0ddc1a15e。上游 Mamba a14b1dff0454a3bc27d9eb31355dc01e4b2490ec，Apache-2.0|
|State Debt src/scan_precision.py|elasticmamba/inherited/scan_precision.py|原 SHA-256 0b9ba7c476538508f1b4d63268d1b6826a7a36b4f02732af55028858cb3af59d。仅改项目内 import，补丁仅影响本进程|
|State Debt docs/Mamba-LICENSE|licenses/Mamba-LICENSE|逐字节保留 SHA-256 760939b000194d04548ede6a857bbe735d1695d8422ec85955c8e2bd7f4b95c5|

Packed 对照按文件直接调用旧运行实现。服务器四个执行依赖的 SHA-256 与 Mac 旧项目只读副本一致。新 cuda_packed.py 使用固定请求入口和独立的 cache 初始化，保留旧模型内部实现和原属历史。 [Packed 代码摘要](results/packed-370m-b1-v13/metadata.json)

## 收尾复查发现的旧项目更新

最后一次只读核查的 State Debt 本机 HEAD 为 872ad8a479a76928f0d0af728a49711f6a33b822。新增 research/evidence-driven-redesign 在 Phase 3I 后延伸了固定子空间 bucket/Graph、暂停分支共享 B 因子、历史学习曲线复核及存储控制。固定 SPAR112 bucket 门禁通过，Graph 有局部改进，和同优化 StateFull 的热请求对照仍较慢。短分支因子有缓存容量与物化时延取舍，长分支收益减小，且有 Native 精度拒绝。CPU offload/INT8 控制因资源争用无新实测。历史曲线复核指出 Joint 初始质量差异可解释部分恢复速度差，本项也必须报告初始质量。该更新未新增适配训练或独立确认。当前项目实验原输入与旧代码继承锁保持原有来源，更新只纳入结论与复用线索。
