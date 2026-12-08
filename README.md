# ElasticMamba-Serving

探索从预训练 Mamba 构建请求级固定配置的弹性子模型。Head 控制内部计算宽度，State Dimension 控制递归状态容量。每个请求在 Prefill 前固定配置，Decode 沿用同一配置。多轮会话沿用原模型与状态布局，改变配置则从空状态重算历史并计费。

[Phase 1 研究目录](research/phase1/)包含协议、结果、来源映射和阶段判断。当前覆盖 Mamba2 FP32 CPU 参考、A100 原生 CUDA 数值门禁、静态性能与两档共享切换试点。正式质量确认和混合服务负载另行验收。

## 复现

Python 3.9、NumPy 2.0.2。加载公开权重额外使用 PyTorch 2.8.0。

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m unittest discover -s tests -v
    .venv/bin/python -m pip install torch==2.8.0
    .venv/bin/python -m elasticmamba.checkpoint_gate --checkpoint /path/to/pytorch_model.bin --config /path/to/config.json --revision MODEL_REVISION --output /path/to/new-result.json

权重与配置可从 [官方 Mamba2-130M](https://huggingface.co/state-spaces/mamba2-130m/tree/3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49) 获得，输入 SHA-256 与结果一起保存。结果文件使用独占创建，复验时指定新文件名。

## CUDA 筛查

已验收环境使用 A100、CUDA 12.8、PyTorch 2.7.0a0+7c8ec84dab.nv25.03、Triton 3.3.1、mamba-ssm 2.3.2.post1、causal-conv1d 1.6.0。在独立环境中预先准备兼容依赖，另设项目级 Triton/CUDA 编译缓存。把官方权重及 config 放于同一只读目录，运行以下命令。

    TRITON_F32_DEFAULT=ieee python -m elasticmamba.cuda_screen --model /path/to/model --batch 16 --output /path/to/new-run
    python -m elasticmamba.summarize timing /path/to/new-run

源代码版本及权重哈希见 [来源清单](research/phase1/SOURCE_LOCK.json)。其他试点入口包括 cuda_quality、cuda_lambada、cuda_state_quality。数据划分、资源比较规则与已知失败分别见 [协议](research/phase1/PROTOCOL.md) 和 [实验日志](research/phase1/LOG.md)。
