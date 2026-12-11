# Literature and claim scope

The audit checks original methods and accessible implementations on 2026-12-10, with architecture/precision/benchmark metadata additionally checked on 2026-12-11. Historical implementation fingerprints remain in the Phase 10 source ledger.

| Work | Existing mechanism | Consequence for this paper |
|---|---|---|
| GHOST/GHOST2 | Forward controllability/observability scoring and physical B/C coordinate deletion | Native slicing is an existing method. Add equally trained GHOST2 initialization, identify mechanism adaptation and calibration differences. [Original](https://arxiv.org/html/2602.11408) |
| BASS/SPAR | Balanced state basis and spectral allocation, retrieval protection, explicit post-nonlinearity mapping | Match recovery training and physical operator optimization. Basis absorption is a learning approximation. [Original](https://arxiv.org/html/2610.36617v2) |
| SPARE | Compact recurrent writes/reads and uniform/heterogeneous ranks in hybrid models | Compact execution and rank allocation are covered. [Original](https://arxiv.org/html/2611.07552v3) |
| CompreSSM | In-training balanced truncation and progressive reduction with selective-model limitations | Recovery or rank curriculum alone is insufficient novelty. [Original](https://arxiv.org/html/2510.02823) |
| Minitron-SSM | Group-aware pruning and distillation of pretrained hybrid models | Existing recovery framework, different structural axes. [Original](https://arxiv.org/html/2504.11409v2) |
| SCBench | Independent shared histories and sequential multi-turn cache evaluation | Report lifecycle, actual preceding dialogue and task-specific loss. [Original](https://arxiv.org/html/2412.10319) |
| Distill and Replay | Old-task replay and teacher distillation for continual language learning, with compression evidence | Ordinary replay is a strong training baseline, not a new state-specific objective. [Original](https://aclanthology.org/2020.coling-main.318/) |
| InsCL | Instruction-informed replay selection using task similarity and instruction complexity | Data selection and replay proportion need fair matched controls. [Original](https://aclanthology.org/2024.naacl-long.37/) |
| Recall with Reasoning | Teacher summarization and recall reasoning for long-context Mamba | Memory supervision and preservation have direct precedent. This study uses simpler replay with no added inference prompt. [Original](https://aclanthology.org/2025.emnlp-main.235/) |
| Tree Training | Parent-state routing, causal Conv history and differentiable partition boundary | Separate shared-training paper currently NO-GO. [Detailed audit](SHARED_TRAINING_NOVELTY_AUDIT.md) |

Dynamic Compression revisits raw history after task revelation. Its memory accounting and access assumptions differ from a one-pass native compressed model. Our checkpoints do not retain an uncharged copy of source text in the recurrent state. [Original](https://arxiv.org/html/2608.17896)

The main potential contribution is controlled empirical evidence linking matched recovery, actual native/rotated execution costs, and independent functional boundaries. Formal QA confirmation is evaluated independently of general model replacement. A finding that ordinary replay improves Full and compressed models supports a training-recipe conclusion. A low-rank-specific claim additionally requires a matched interaction against trained Full and BASS.

## Architecture, precision and benchmark references

Mamba2/SSD establishes the structured recurrence underlying the present fixed-rank implementation. Quamba2 provides offline reordering and grouped quantization for selective SSMs; its executable official370M cache is a concrete reason to avoid a global FP32 memory-Pareto claim. The native/rotated comparisons and the quantized reference retain different precision and recovery scopes. [Mamba2/SSD](https://arxiv.org/abs/2405.21060), [Quamba2](https://proceedings.mlr.press/v267/chiang25a.html).

MRQA unifies multiple QA sources to evaluate generalization. This project's source-held-out, shortened-window and same-document-foil adaptation is a local diagnostic; it is not the official MRQA open-answer evaluation. [MRQA](https://aclanthology.org/D19-5801/).

ElastiLM establishes elastic Transformer submodels and request objectives, and MatMamba jointly trains nested dimensions in both language and vision models. Fixed-width independent state configurations here are not a reproduction of MatMamba joint training, nor an innovation in elastic serving. Bibliographic metadata was rechecked from the primary records when completing the manuscript. [ElastiLM](https://arxiv.org/abs/2409.09071), [MatMamba](https://arxiv.org/abs/2410.06718), [CompreSSM v4](https://arxiv.org/abs/2510.02823), [Minitron-SSM](https://arxiv.org/abs/2504.11409), [SCBench](https://arxiv.org/abs/2412.10319), [Prefix Sharing](https://arxiv.org/abs/2410.20305).
