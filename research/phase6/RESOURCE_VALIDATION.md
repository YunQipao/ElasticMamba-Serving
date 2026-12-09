# 环境与资源验收

100 直连恢复。Phase 5 研究分支的冻结 Git bundle、已展开树、私有归档均完成双端 SHA256 校验。历史主目录为交付和冻结树，版本以经核验的交付物和清单为准。Phase 6 用独立只读源码树和项目 GPU 锁运行。已确认 NVIDIA A100-SXM4-40GB、PyTorch 2.7.0a0 和 mamba_ssm 2.3.2.post1。Mac 的 PyTorch 2.8 MPS 首种子保留为独立运行产物。

## 固定形状数值门禁

对比参考模型与安装的 CUDA 原生 Mamba2，batch 2、17 Prefill、6 Decode。逐层检验 Conv 的 K−1 可续接尾部和全部 SSM 缓存，使用历史 `atol=.002, rtol=.0002, relative_l2<=2e-5`。两个模型的 Prefill、Decode 和所有观测缓存均通过。

| 档位 | Prefill logits 相对 L2 | Decode logits 相对 L2 | 每会话实际 Conv + SSM |
| --- | ---: | ---: | ---: |
| Native Full128 | 1.69e−6 | 1.34e−6 | 19,562,496 B |
| Native GHOST112 | 9.68e−7 | 1.18e−6 | 17,190,912 B |

实配 recurrent 缓存下降 **12.12%**。这是未训练原生结构的缓存实测。质量确认中的训练模型仍用参考路径，未在本阶段进入正式 Packed、CUDA Graph 或延迟验收。BF16 和 Nsight HBM/L2 继承 BLOCKED。 [正式数值探针](functional_subspaces/cuda_gate)
