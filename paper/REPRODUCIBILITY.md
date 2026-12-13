# Reproduction and artifact scope

The manuscript is an endpoint-limited empirical study of Mamba-2 (370M), with historical130M diagnostics. Code and aggregate evidence are available in the local submission package; this task does not authorize publishing it or submitting the paper. Model weights, adapters, raw source/derived data and machine logs remain outsideGit. Hashes identify artifacts but do not make access to them automatic.

## What can be reproduced from aggregates

From the repository root:

```bash
python -m elasticmamba.phase13_evidence_audit \
  --output "$NEW_AUDIT_JSON"
python -m elasticmamba.phase13_figures \
  --output "$NEW_FIGURE_DIRECTORY"
python -m unittest discover -s tests -p 'test_*.py' -q
```

NumPy is needed for statistics and PyTorch for numerical tests; Matplotlib is an optional plotting dependency. Use a fresh figure output directory. The endpoint audit reads the immutable Phase11/12 records, checks receipt hashes and quality/performance bindings, and emitsJSON/CSV. It does not rerun or choose quality outcomes. Figures retain separately corrected primary-ranking/secondary-EM families and do not connect different recipes into a universal Pareto frontier.

## Model and data reconstruction

Obtain independently authorized public`state-spaces/mamba2-370m` assets and the GPT-NeoX tokenizer. Verify the exact pretrained-weight/config/tokenizer SHA values in the inherited asset receipts. Mamba-2 has48 layers, original state dimension128, residual width1024 and a tied embedding/output matrix. All experiments keep residual/expanded/head widths andD pathway unchanged. Persistent parameters/states areFP32; both compared execution paths use the inherited common FP64 transition-prefix accumulation repair and disableTF32. BF16 remains outside the accepted scope.

The rotated comparator uses the inherited2,048-token balanced write/read calibration, with the exact basisSHA and state-orderSHA identified in the quality bindings. Its orthonormal mechanism followsBASS; it is not the full official author setup. Historical spectral coordinate and separateGHOST2-statistic initializers are distinct. Never load an adapter into a different rank, order, coordinate frame or parameter range. Selected96 B/C+Conv/bias recovery has9,483,264 parameters; all128-row adaptation has12,644,352. PhysicalFull state remains128 even when its adaptation suffix is96 or64.

Reconstruct public-source fixtures using the pinned source revisions and compiler code in the Phase9–13 runbooks. Canonical MediaWiki IDs/redirects, recorded-source exclusions, candidate construction, exact tokenization and history-window clipping are part of the artifact, not interchangeable prompts. The final Phase12 primary fixture is SHA256`9313d0cbd32ba167004599482e58948210308dc74e90fb8a63915fbaf606a68b`. It has320 NQ and320 TriviaQA-Wikipedia articles, one question/article; both sources useWikipedia. The final Phase13 supplementary fixture is SHA256`473d5f4ba165a352cc15a14186949105bb4a9e30891f1346259dd64ae9a39c56`, with32 development and128 blind articles/source. Original source maps/text and old restricted archives are not included in the public package. Exact end-to-end replication therefore requires separately authorized artifacts or deterministic reconstruction of the pinned source manifests; a matching aggregate alone is insufficient.

The ordinaryB recovery uses2732 updates,1,057,624 targets, CE/KD=.75/.25, frozenFull teacher, AdamW1e-4 and clip1. Seeds10101/12101 share the reported article cohort, not additional independent test documents. State64P10 uses a different initializer/seed/recipe and is a separate comparison. Training actual inputs, padded positions, parameter scope and contention-sensitive process time are recorded independently; none equals exclusiveGPU time by definition.

## Functional baselines

The Phase13 supplementary interpolation uses only same-GHOST2-frame correctedPhase12 R0/BAL native96 seed12107 final680 checkpoints, with complete endpointSHA and a development-only alpha freeze. The resulting model merges into a single physical model; no online ensemble or basis is introduced. This is an application of standard weight interpolation, not a new merge algorithm.

The bounded efficient-replay runner exposes exact full-vocabularyFP32 teacher-logit caching at supervised memory positions. Cache identity includes teacher asset/configuration/source fingerprints and exact token inputs. Each loaded tensor has a payloadSHA; no top-k or quantized approximation is substituted. Stored values round-trip bitwise; equivalence to a differently batched fresh teacher is checked at the unchanged FP32 tolerances, not assumed bitwise across kernel shapes. Cache construction, fresh validation, hits/misses, bytes and both actual and cold-equivalent teacher budgets must be charged. `RANDOM` and`DEFICIT` keep the same total targets and common language/QA objectives; their task allocation and actual context lengths differ and are priced. A small repeated fact pool is not equivalent to the larger historical pool. Do not infer identical quality from identical objectives or equal target counts.

## CUDA and timing reconstruction

Use the pinned inherited environment receipts and an independent frozen source checkout. Do not modify an active experiment or an old environment. New training/quality can share a GPU only with measured headroom; keep the3GiB reserve target, accounting for peaks/variance. The Phase12 transient1.43GiB minimum is a disclosed miss, not an accepted operating rule.

The original numerical gate requires both allclose(atol=.002,rtol=.0002) and relativeL2≤2e−5 for Prefill/Decode logits and everyConv/SSM state, plusGraph/Eager and real-document probabilities. Top1 agreement is insufficient. Every accepted performance process binds checkpoint, stored quality, fixture, basis, tokenizer and execution-source hashes. Formal timing requires an observed quiet window. Use synchronized host`perf_counter` elapsed consistently, including launch overhead; this is not isolatedCUDA-event kernel time.

Graph request cost includes EagerPrefill plus capturedDecode, on fixed teacher-forced streams. It excludes tokenization, sampling, networking and a Serving scheduler. Report TTFT/TPOT, three independent-process observed ranges, actualConv/SSM bytes, unique weights/basis/adapters, timed/lifecycle allocator peaks, driver-sampled lower bounds and cold stages separately. The reference harness retains conversion/validation parents and persistent compiler caches; its cold/lifecycle costs are not a minimal standalone loader. Batch1/32 and1GiB-cache screens are single-process observations. The completed Phase12 grid is reused, never rerun just to obtain a more favorable ratio.

## Author-review PDF

`paper/render_manuscript.py` renders the manuscript, embedded figures and the complete human-readable bibliography into a generic A4 review PDF. It requires ReportLab and the DejaVu TTF font family. Supply `--font-dir` and `--output`; no venue template, authorship or anonymity compliance is implied. Rendering uses the Markdown as the scientific source, with the displayed recurrence typeset equivalently. The final review PDF is visually checked page by page; the final source revision is identified by the local branch commit and delivery manifest.
