# 质量恢复

**Phase 1 状态 BLOCKED。** 未运行新 LoRA/KD、正式自然语言及记忆确认。26 万、100 万、400 万预测 Token 的学习曲线均待测。先通过公平 Full 对照的性能筛查，再投入适配。

## ElastiLM 配方核查

论文 §3.2 写每个子模型约 5000 万 Alpaca-cleaned Token、默认 rank 8、next-token 目标。官方提交 043ad233695e43b2229cf741f06c443ccd8ba9a1 的 LLMPruner/scripts/09.sh 转发到五种基座脚本。所查 90% 脚本设置 rank 8、2 epochs、学习率 1e−4、batch 64。post_training.py 默认 micro-batch 4、cutoff 256、LoRA alpha 16/dropout .05、warmup 100、adamw_torch、FP16。CLI 的默认 epochs、batch、学习率分别是 5、128、3e−4，启动脚本有覆盖。默认训练掩去 prompt 的输入标签，仅以实际预测标签计量训练预算。论文总 Token 和脚本实际受监督标签数需分开记录。 [论文](https://arxiv.org/html/2409.09071v2#S3) · [90% 脚本](https://github.com/yinwangsong/ElastiLM/blob/043ad233695e43b2229cf741f06c443ccd8ba9a1/LLMPruner/scripts/llama3_prune_tune/09.sh) · [训练入口](https://github.com/yinwangsong/ElastiLM/blob/043ad233695e43b2229cf741f06c443ccd8ba9a1/LLMPruner/post_training.py)

## 历史约束

State Debt 3D 的约 262k 预测 Token 试点中，83% KD 恢复约 86% 语言缺口，关联召回 17/64，Full 50/64。同预算适配 Full 的语言 NLL 更好。3E 普通记忆混合恢复了相当部分颜色，但窄候选语言差仍约 .55。3G 两 seed 的未训练数字模板上有有限增量，方向/LAMBADA 未建立普遍性。当前证据支持把普通恢复作为低成本候选，并把语言、各类记忆和同预算 Full 设为独立门槛。
