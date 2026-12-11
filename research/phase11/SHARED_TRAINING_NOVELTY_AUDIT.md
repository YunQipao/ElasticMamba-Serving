# Shared history novelty audit

Tree Training v5 Appendix A.2 replaces sequential predecessor state with parent state, uses a differentiable state list, and lets sibling gradients accumulate through the common parent. A.3 restores the parent's causal-convolution context across DFS backtracking. B.7 routes recurrent and convolution states through differentiable partition gateways. These cover the essential mechanisms of the present shared-history implementation. Our experiment adapts their mechanism to the existing FP32 Mamba2 reference API. It does not reproduce the original hybrid model, fused DFS implementation or reported speedup. [Tree Training v5](https://arxiv.org/html/2511.00413v5)

The Phase 10 reference avoided repeated prefix computation and improved high-branch memory and time. It compared independent batching to a shared prefix. The additional Phase 11 controls are sequential gradient accumulation and non-reentrant activation checkpointing, with equal objectives, teacher targets and AdamW updates. Measure all four strategies at 256/1024/2048 history tokens and 2/4/8/16 branches. Count cached teacher forward and student update separately, preserve OOM and consistency failures, and report the greatest tested successful branch count. A bounded test grid is not a maximum-capacity search.

The current independent-paper decision is NO-GO for novelty. An empirical implementation appendix remains GO. A new scheduling claim needs a mechanism beyond existing state routing and measured dominance over the strong controls. Prefix Sharing already establishes reuse of common prefixes under a shared objective. [Prefix Sharing](https://arxiv.org/html/2410.20305)

State-aware recomputation also jointly prices state preservation and activation replay. Any future planner must distinguish itself from existing replay contracts, snapshot policies and measured recovery costs. [State-aware recomputation](https://arxiv.org/html/2611.00590)

## Timing and token denominators

Student forward/backward/AdamW updates are timed after one warmup; teacher targets are prepared once and their cost is separately recorded. Cached-teacher student-update latency is not full online-teacher training latency. A component-summed online estimate must be labeled as an estimate. Effective supervised throughput counts4 targets per future in every method. Logical unique input positions are history+39×branches; independent recomputation processes repeated history. No throughput advantage is claimed by counting duplicated prefixes as additional application work. The largest tested feasible branch count is not a searched hardware maximum.

## Strong checkpoint controls, frozen before any shared-training timing

The original four-method grid uses a whole-model non-reentrant checkpoint. It is not assumed to be the best low-memory checkpoint implementation. Add per-residual-layer checkpointing, and per-layer checkpointing combined with sequential gradient accumulation, on the three predefined high-branch conditions:256/16,1024/16 and2048/8 (history/futures). Re-run the unchanged accumulation/shared/whole-checkpoint/independent methods alongside those controls in the same process, with the same inputs, teacher, losses and optimizer updates. This bounded follow-up executes after the main confirmations and version repeat, with35-minute stage limits and whole-process contention observations. It does not block or redefine the primary paper comparison.

Two CPU tests on the actual reference SSM layer equations pass: per-layer checkpointing preserves ordinary CE/KD gradients under the original FP32 relative gate, and deliberately detaching the early block fails that gate. The completed370M CUDA checks below distinguish accepted and rejected shapes. For every accepted timing claim require the actual unclipped-gradient and optimizer checks, plus no observed outside context. Do not infer superiority over official Tree Training from this mechanism-level reference.

## Model and process scope

This is a separate freshly initialized native96 reference model with selected B/C+Conv adaptation, not a timing measurement of the primary1M QA checkpoint. Each method starts from the same weights, uses the same cached frozen-Full targets, takes one warmup update and three measured AdamW updates, and supervises four targets per future. The first unclipped-gradient comparison is captured before the warmup clipping/update in the newer source. The original grid predates that capture and its optimizer-close flag alone does not certify the strict gradient gate; its costs remain diagnostic until the separate checks are considered. Training peaks include resident teacher/student/optimizer tensors. No compressed-state quality result is inferred from this efficiency probe.

## Completed first-gradient replication

The new unclipped-gradient check compares shared computation with independent gradient accumulation. At256/16, shared relativeL2 is2.581e−5 (max absolute2.172e−6), and at1024/16 it is4.756e−5 (max absolute5.569e−6). Both fail the unchanged2e−5 relative gate despite allclose and optimizer-update agreement. Batched independent/whole-checkpoint at256/16 also fail this stricter relative check (2.625e−5). The corresponding timing advantages are diagnostic, not formally accepted training claims.

At2048/8, shared relativeL2 is1.486e−5 with max absolute8.047e−6 and passes both gradient and optimizer checks. Whole-model checkpoint and independent batching OOM at this condition. The stronger per-layer-checkpoint comparison is separately required before a competitive cost conclusion. This pattern does not disprove the algebraic shared-prefix equivalence or justify relaxing the old threshold. It bounds the current FP32 implementation evidence; no numerical cause is asserted without an isolating test.

## Completed strong checkpoint comparison

Whole-process three-second observations record no outside CUDA context for both strong runs. The table includes all predefined shapes and strategies. Times are medians of three successive student updates in one process, not independent-process confidence intervals. Peaks include resident teacher/student/optimizer tensors; teacher preparation is cached and recorded separately.

| History / futures | Strategy | Student update s | Peak allocated GiB | Relative gradient L2 | Strict cost accepted |
|---|---|---:|---:|---:|---|
| 256/16 | gradient_accumulation | 7.4318 | 5.7830 | 0.000e+00 | Yes |
| 256/16 | checkpoint_accumulation | 12.3347 | 3.4536 | 0.000e+00 | Yes |
| 256/16 | layer_checkpoint | 1.3425 | 4.1875 | 2.625e-05 | No |
| 256/16 | shared_history | 0.5303 | 9.8235 | 2.581e-05 | No |
| 256/16 | checkpoint | 1.4388 | 31.3402 | 2.625e-05 | No |
| 256/16 | independent | 1.0700 | 31.3399 | 2.625e-05 | No |
| 1024/16 | gradient_accumulation | 22.3652 | 9.9549 | 0.000e+00 | Yes |
| 1024/16 | checkpoint_accumulation | 35.6753 | 3.7019 | 0.000e+00 | Yes |
| 1024/16 | layer_checkpoint | 5.1125 | 8.4446 | 4.788e-05 | No |
| 1024/16 | shared_history | 1.4513 | 14.3180 | 4.756e-05 | No |
| 1024/16 | checkpoint | OOM | — | — | No |
| 1024/16 | independent | OOM | — | — | No |
| 2048/8 | gradient_accumulation | 20.8756 | 15.5700 | 0.000e+00 | Yes |
| 2048/8 | checkpoint_accumulation | 33.4785 | 4.0385 | 0.000e+00 | Yes |
| 2048/8 | layer_checkpoint | 6.5939 | 8.3308 | 8.295e-06 | Yes |
| 2048/8 | shared_history | 2.6808 | 18.3222 | 1.486e-05 | Yes |
| 2048/8 | checkpoint | OOM | — | — | No |
| 2048/8 | independent | OOM | — | — | No |

At the accepted2048/8 condition, shared updates take2.6808s and18.3222GiB. Layer checkpointing takes6.5939s and8.3308GiB: shared is59.34% faster, but uses119.93% more peak allocation. Checkpoint-plus-accumulation reaches4.0385GiB at33.4785s, while ordinary accumulation takes15.5700GiB and20.8756s. Shared is therefore a time–memory tradeoff, not the universally lowest-memory method. Effective selected-target throughput is32/update_time, not duplicated history tokens. Whole-model checkpoint and independent batching OOM.

The raw grid successfully allocates shared16-future runs at each history, but most lack the strict gradient proof. The greatest tested fully checked shared condition in the strong set has8 futures; neither number is a searched maximum. Multiple-document batching and a global memory-budget optimizer are UNTESTED. High-branch gains against independent batching do not establish dominance over stronger checkpoint implementations.

L1 algebra/routing: GO, with shape-specific FP32 limitations. L2 empirical appendix: GO. L3 accepted cost tradeoff: limited to2048/8 in this strong comparison;256/16 and1024/16 remain gradient-gate BLOCKED. L4 independent shared-training paper: NO-GO, because Tree Training covers the core mechanism and no additional distinct scheduler is established. [Complete numeric aggregate](records/shared-training-summary.json).
