# ElasticMamba-Serving

探索从预训练 Mamba 构建请求级固定配置的弹性子模型。Head 控制内部计算宽度，State Dimension 控制递归状态容量。每个请求在 Prefill 前固定配置，Decode 沿用同一配置。多轮会话沿用原模型与状态布局，改变配置则从空状态重算历史并计费。

[Phase 1 研究目录](research/phase1/)包含协议、结果、来源映射和阶段判断。当前入口是 Mamba2 FP32 CPU 正确性参考。正式 CUDA、质量恢复和服务资源比较待验收。

## 复现

Python 3.9、NumPy 2.0.2。加载公开权重额外使用 PyTorch 2.8.0。

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m unittest discover -s tests -v
    .venv/bin/python -m pip install torch==2.8.0
    .venv/bin/python -m elasticmamba.checkpoint_gate --checkpoint /path/to/pytorch_model.bin --config /path/to/config.json --revision MODEL_REVISION --output /path/to/new-result.json

权重与配置可从 [官方 Mamba2-130M](https://huggingface.co/state-spaces/mamba2-130m/tree/3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49) 获得，输入 SHA-256 与结果一起保存。结果文件使用独占创建，复验时指定新文件名。
