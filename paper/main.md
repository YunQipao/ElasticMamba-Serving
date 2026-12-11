# What Survives State Compression? A Matched-Training Study of Native and Rotated Selective State Space Models

**Working Phase12 revision: final confirmation tables pending verified output retrieval.**

## Abstract

Reducing a selective state space model's recurrent state can lower active memory without changing its residual or expanded computation width. Coordinate deletion and balanced state rotation already provide this capability; their recovery quality, execution costs and functional regressions require matched evaluation. We study pretrained Mamba2 models, comparing physically native states with rotated states under identical data, output-distillation targets and selected B/C-plus-convolution adaptation. We additionally train a wider-row rotated recovery control exposing all original B/C coordinates and a wider Full control. The historical State96 comparison passes a−5pp candidate-ranking margin against matched BASS on two recorded sources and reduces batch16 Graph request time by12.03% and7.09% on one software stack. Its active cache is24.25% smaller thanFP32Full, whereas the older-stack reduction is4.912%, below the prespecified5% practical threshold. The new independent article confirmation, second-seed/all-row quality and new State64 execution are explicitly pending final output retrieval. We distinguish complete-answer candidate ranking from open generation and context use, and separate training-induced forgetting from compression-related deficits. Ordinary balanced replay is evaluated as a prior-art recovery control. The contribution is a checkpoint-bound empirical study with explicit scope, independent article provenance, numerical validation and cost accounting, rather than a new pruning, distillation or replay algorithm.

## 1 Introduction

A recurrent language model retains a fixed-dimensional state instead of a growing attention cache. This makes state capacity a practical resource axis, but fewer state coordinates do not automatically produce a better deployed model. A compressed state may preserve candidate-answer preferences while losing natural generation or delayed recall. Restoring a model with question answering may also change memory functions in an uncompressed Full model. Finally, a compact representation can incur input/output transforms that dominate the time saved by smaller recurrent tensors.

We ask three empirical questions. First, how do native and rotated state representations compare after the same recovery supervision, including a stronger rotated adaptation range? Second, which apparent quality differences reflect historical information rather than answer priors, and which losses arise from recovery training itself? Third, do exact quality checkpoints offer measured resource benefits after equivalent execution optimization?

We focus on Mamba2-370M State96 as the main comparison, with State64 as a low-capacity functional boundary and historical130M experiments as a scale diagnostic. The original state dimension is128. Residual width, expanded computation width, heads andD skip path remain unchanged. This is fixed-configuration request execution, not mid-request width switching or a serving scheduler.

Our contributions are a matched-training comparison with selected-row and all-row controls; an independently sourced, article-disjoint complete-answer benchmark with open-answer and context controls; and a numerical-gated, exact-checkpoint execution study. We report unsuccessful recipes, capability-floor failures and stronger-baseline limitations. We do not claim that ordinary recovery, coordinate slicing, state rotations or shared-prefix routing are original algorithms.

## 2 Related work

GHOST selects physical B/C coordinates with grouped output-aware saliency. BASS/SPAR uses write/read statistics, balanced subspaces and protected layerwise allocation; SPARE studies state-aware compact execution in hybrid recurrent models. CompreSSM and Minitron-SSM investigate learning/compression and structured pruning. These are direct precedents for the mechanisms compared here. The inherited spectral-coordinate initializer is not labeled as a complete officialGHOST reproduction; a separately constructed GHOST2-statistic initializer is also tested. Mechanism adaptation, complete reproduction and newly trained artifacts are identified separately in the evidence ledger.

ElastiLM and MatMamba motivate recovery and nested capacity, but this study does not introduce another head-ranking scheme or claim multi-rank training novelty. Distill and Replay, Learning without Forgetting and PCGrad provide established approaches to preserving old functions or coordinating tasks. We diagnose gradients before invoking conflict as an explanation; replay improvements shared byFull and compressed models are training-recipe effects.

HELMET and SCBench motivate diverse functional endpoints, controlled context conditions and explicit cache lifecycles. Our local base-model QA tasks are derived diagnostics, not official benchmark scores. Tree Training already covers differentiable recurrent parent-state routing and convolution history across branches; inherited shared-history results remain an appendix. References and the Phase12 novelty audit document the exact sources and implementation scope.

## 3 Representations and recovery controls

### 3.1 Native and rotated recurrent states

For a fixed local input trajectory, suppressing head/group indices, write the Mamba2 recurrence as

\[
 S_t=\alpha_t S_{t-1}+u_t b_t^\top,\qquad y_t=S_t c_t+D\odot u_t.
\]

The transition is scalar within a head. A full-rank invertible state change can transform writes and reads consistently; a thin state basis retains only a subspace. This local algebra does not remove nonlinear inter-layer effects or prove that a reduced model preserves language behavior. In particular, a general dense transform cannot commute through causalConv andSiLU. A physically native low-rank student learns its B/C projection and convolution parameters; it does not absorb an arbitrary post-nonlinearity rotation exactly.

The native path directly produces the retained coordinates and needs no online dense state basis. The rotated path retains the original pre-nonlinearity B/C channels, then writes/reads a compact state using the fixed basis and equivalent merged projections where legal. Both preserve the full head, residual and expanded widths. Current kernels tile112/96/128 similarly; memory reduction alone is not a latency theorem.

### 3.2 Training matching and stronger baselines

The main recovery uses pretrained frozenFull outputs with CE/KD weights.75/.25, temperature1, AdamW1e-4 and gradient clipping1. The frozen B sampler mixes public-book language targets with natural QA, continuation and cue-based reconstruction from the same training source. All new primary arms use2732 updates and the identical seeded schedule. Final checkpoints are fixed before confirmation;84/680/1366 snapshots are development curves, not confirmation-selected endpoints.

Selected-row native96, BASS96 and physicalFull128 adapt9,483,264 parameters. The nameFull96 refers to96 adapted B/C-coordinate rows, not a96-dimensional Full cache. StrongerBASS96 adapts all128 original rows while retaining96 recurrent coordinates; widerFull128 is a separate range control. Parameter matching does not make these function classes identical. All five second-seed arms complete2732 updates with1,057,624 supervised positions:1,049,088 language,3,072 QA and2,732 each continuation/reconstruction. Each processes1,499,896 actual inputs and1,835,904 padded teacher positions in2,732 teacher forwards. All-row BASS and widerFull adapt12,644,352 parameters. Observed process walls range25.8–48.8 minutes under changing contention; they are not exclusive GPU-compute comparisons. See the training-cost figure and exact counters.

We record predicted targets, actual input positions, padded teacher positions, teacher forwards, parameter counts, synchronized teacher-section time, process wall and peak. Teacher time is part of process wall, not an additional budget. Co-resident training/quality is admitted with measured memory headroom; wall comparisons under changing contention are not exclusive-GPU-time comparisons. The saved native-wall-budget prefixes are therefore a labeled diagnostic rather than proof of precisely matched GPU compute.

![Second-seed training counters and contention-sensitive process wall](../research/phase12/figures/second-seed-training-cost.png)

## 4 Evaluation and confirmation protocol

### 4.1 Article-level provenance and endpoints

The final confirmation has320 NQ and320 original TriviaQA-Wikipedia articles, one fixed question per canonical Wikipedia page ID. Release metadata and archived MediaWiki redirects identify articles. Exclusions include known training/development/evaluation articles, normalized questions and prior full-passage16-word shingles. Unknown candidate identities are rejected. Canonical-ID hashes keep development disjoint from every blind-length variant; cross-source article IDs and shared observed content are also excluded. This certifies recorded source isolation, not absence of pretraining exposure or every semantic web mirror.

A separate32-article/domain Full-only development set passes the frozen chance-floor and50% point-accuracy requirements at128/256/512. The predeclared longest-passing rule selects512. Release answer spans and a deterministic desired position choose the visible window; passage boundaries clip placement. Histories include shorter passages and do not have a uniform answer-position distribution. Answers span1–8 tokens. Candidate token lengths and lexical types are matched within each article; mean complete-answer token log probability is primary, with first-token scores separate. Open greedy EM/F1 uses no candidates, at most12 tokens and newline/EOS stopping. These are local derived tasks, not official NQ/TriviaQA open evaluation.

A staged source-integrity audit invalidated two preliminary cohorts before final matched-model confirmation. The final exclusion set contains3,095 canonical articles and conservatively covers all442/48 SQuAD train/development titles,721 QuAC validation titles and100 CoQA Wikipedia validation titles, together with five prior question catalogs and observed content. Metadata joins preserve redirects and exact title encodings. An execution-side read-only audit checks14,571 historical token streams containing1,731,050 tokens, including the old training/evaluation banks. A prospectively specified literal16-token rule removes one further candidate; the admitted fixture has zero16/32-token overlaps in both development and blind splits. This is recorded-source isolation, not complete semantic or pretraining decontamination.

The sole admitted primary artifact is SHA256`9313d0cbd32ba167004599482e58948210308dc74e90fb8a63915fbaf606a68b`. Every64 development object remains unchanged, preserving the Full-only512 selection. The entire final13-checkpoint matrix is restarted under this artifact. All preliminary source-invalid outcomes and process costs remain archived, and no scores are stitched across versions. The original MRQA TriviaQA-web release was changed before model scoring because strict exclusions could not supply the planned audited sample; the new Wikipedia domain cannot directly confirm the historical web-domain result.

Correct, absent, unrelated, literal-counterfactual and constructed reference-answer histories separate complementary behaviors. A reference history is not autonomous dialogue. Canonical candidate casing differs from the first passage mention in108/320 Wikipedia cases, and only202/320 complete candidate token sequences occur literally in their histories, versus320/320 NQ histories. All candidates have matched complete token lengths and distinct first tokens; the inherited first-token diagnostic remains less complete than the primary full-answer score. Fixed surface effects and candidate priors limit a pure-memory interpretation. No post-outcome reformatting rescues the confirmation.

### 4.2 Statistics and claim hierarchy

Primary ranking reserves alpha=.05/12 for two seeds, three references and two domains, using100,000 paired article bootstrap resamples and a−5pp noninferiority margin. Missing historical all-row controls remain UNTESTED. We report per-source, macro and weakest-source effects, original-correct retention and new errors; seeds share articles and are not additional independent documents. Open-answer/control intervals are separately labeled. Historical variance suggests that320/domain may not establish a5pp open-EM margin; rank noninferiority cannot supply that claim.

A new384-family complete-answer recall suite balances all four labels within4/8-fact loads and tests random records, two-word colors/relations and four-digit numbers, each at paired near/far distances. The128 independent families/task are the inferential units. Training, development and confirmation use distinct keys and surface forms. No-history and matched-load unrelated-history conditions measure agreement with the original answer. Full ability must exceed chance under simultaneous correction before a pretrained-function preservation claim. Additional question-agnostic first/last-fact and majority-answer controls expose task priors; exceeding25% alone does not demonstrate correct queried-record retrieval. These controls do not replace the frozen quality gates. Near/far relocate filler as well as query delay and are not a pure causal forgetting intervention.

We distinguish mechanism correctness, bounded research value, independent algorithm/resource advantage and paper/deployment readiness. General replacement still requires languageΔNLL upper≤.1, every capable principal memory difference lower≥−5pp, and original numerical gates. A scoped ranking/resource result need not satisfy general replacement, but must disclose its narrower domain.

## 5 Independent quality and resource results

### 5.1 Matched quality and stronger rotated recovery

[PENDING FINAL RESULT: sole-admitted640-article scores, two-seed native/BASS/matchedFull and stronger all-row BASS comparisons,100,000-resample simultaneous ranking intervals, macro/weakest-domain/answer-length results. No final Phase12 quality acceptance is inferred from the two withdrawn source-invalid runs.]

[PENDING FINAL RESULT: admitted-cohort original/none/unrelated/counterfactual/reference-history controls, original-correct retention, new errors and open EM/F1. Open noninferiority requires its own interval and cannot borrow candidate-ranking acceptance.]

### 5.2 Checkpoint-bound execution

Every timing artifact binds its exact adapter/checkpoint SHA, quality output and fixture. Timed request streams are identical seeded teacher-forced tokens at fixed Prefill/Decode lengths, rather than complete free-generation QA latency. Adapter tensors are merged; weights, basis buffers and runtime caches are counted separately. Weights and persistent Conv/SSM states areFP32. All compared Native/Packed backends inherit the same FP64 transition-prefix accumulation repair; this is not an unmodified-stock-kernel claim. Correctness requires both FP32 allclose(atol.002,rtol.0002) and relativeL2≤2e−5 on logits and allConv/SSM states, Prefill/Decode and Graph/Eager, plus eight-document answer-probability checks. Top1 agreement is insufficient. BF16 and Nsight counters retain their historical blocked status.

Phase11's90 accepted independent processes are reused rather than rerun or pooled. For the historical seed at batch16, Graph request reductions against matchedBASS are12.03% for128/128 and7.09% for512/64, positive in all three rounds. Native96 active cache is24.25% smaller than FP32Full and essentially equal to same-rankBASS. The same-A100 older-stack reduction is4.912%, below the frozen5% practical gate, so software-independent practical acceleration is not established. Native conversion can have a larger lifetime peak despite a smaller timed peak.

[PENDING FINAL RESULT: new stronger-baseline and State64 exact-checkpoint clean-process measurements, numerical/probability/Graph gates, TTFT/TPOT/request, active bytes, weights/bases and cold/lifetime peaks. No historical quality is attached to a different new endpoint.]

Formal processes use quiet observed single-context windows and interleave layouts across three rounds. Report observed process ranges separately from statistical confidence intervals. The peak counter through the first request also includes model construction. First-process-request instrumentation precedes numerical validation and includes resident conversion/validation parents with shared persistent compiler caches; it is not minimum standalone cold deployment. Module-to-model-ready, first actual request, after-validation timing, lifetime peak and timed peak are separate quantities. The one-GPU study cannot establish hardware universality. QuantizedFull uses a different precision/training comparison, and paused INT8 payload compression is not active recurrent-state quantization.

## 6 Training forgetting and functional recovery

Historical130M Full adaptation reduces near-color recall from74.48% to27.08%. In the exact historical370M primary checkpoints, native96 and adaptedFull both show a−16.15pp near-color gap against originalFull on the old bank. Compression is therefore not the sole origin of functional regression. Different tasks recover unequally, and some historical Full endpoints fail the chance-floor requirement; those cannot support reliable preservation claims.

The earlier answer-positionR05 supplement raises native96 near-color recall from69.27% to98.44%, but far numbers and some naturalQA remain deficient. Its padded teacher cost is approximately7.7times the relevant union-envelope ordinaryB reference, so equal supervised-target counts do not imply equal compute. Those checkpoints are distinct from the main1M quality/resource artifacts.

The bounded new comparison uses ordinary balanced answer replay and a length/target-envelope-matched language replacement control, across native96/BASS96/Full. The frozen endpoint is680 updates and263,243 targets per arm, with no automatic1M expansion. [PENDING FINAL RESULT: completed corrected six-arm memory/QA/development comparisons and teacher cost.] Question-agnostic majority answers already yield41.80%,47.66% and49.41% for colors,numbers andrelations, respectively; merely exceeding25% is insufficient evidence of queried-record retrieval.

[PENDING FINAL RESULT: fixed P10-native64/BASS64/matchedFull1M fresh article outcomes and checkpoint-boundFP32/Packed/Graph resources. Historical near/far color improvements88.54%/82.81% do not establish universal retention or validate the new complete-answer tasks.]

We do not infer gradient conflict merely from accuracy tradeoffs. The development probe measures B/C andConv gradient cosines/norms and actual losses after one fixed QA update, restoring parameters between independent bundles. The initial reconstruction prompt was semantically invalid and is excluded; its correction is separately evaluated. The corrected two-seed CE-only probe uses the same16 independent development bundles in native96 and matchedFull. Median QA–color/number/relation gradient cosines are mostly positive; continuation is weakly negative, with native medians−0.0109/−0.0142 across the two seeds. Corresponding one-step true CE changes are recorded rather than inferred from cosine alone. This local CE probe does not establish conflict under the full recovery objective or a compression-specific cause. [PENDING BOUNDED PROBE: actual.75CE+.25KD gradients and CE changes at the already frozen balanced endpoints.] Standard replay or task sampling improvements are attributed to prior art; no additional loss or independent function-retention algorithm is claimed without a distinct mechanism and matched evidence.

![Local functional gradient alignment](../research/phase12/figures/development-gradient-alignment.png)

## 7 Discussion and limitations

This study compares small pretrained selectiveSSMs, principally one370M checkpoint family and one available GPU. Scalar-within-head transition algebra does not establish results for coordinate-specific transitions or arbitrary hybrid architectures. Native rank reduction also narrows pre-nonlinearity B/C features, while BASS retains128 original channels; a deficit cannot isolate recurrent storage capacity alone. Selected-row matching and wider-row recovery answer different fairness questions, and equal teacher/input positions do not certify equal student-kernel compute. Two seeds improve robustness evidence but do not characterize all recovery variability.

Candidate ranking can preserve correct and incorrectFull preferences, and substantial answer priors limit its interpretation as memory. Canonical article IDs improve source isolation but do not prove unobserved-pretraining purity. Open generation, autonomous dialogue, longer histories, lower precision, quantized matched recovery and another GPU require their own evidence. New memory-suite controls identify format/task-specific behavior rather than universal information capacity. No effective-rank diagnostic is converted into a full-model minimum-state theorem.

The present draft is not final submission approval. The stronger baselines have been trained and the final source audit passes, but the admitted statistical confirmation and new execution receipts remain missing from the verified local export after an endpoint access interruption. Missing evidence is marked pending rather than silently replaced by preliminary scores. The main empirical study does not depend on discovering a new replay method.

## 8 Conclusion

Matched recovery and exact-checkpoint accounting are necessary to interpret state compression. Historical native96 evidence supports a scoped quality/resource comparison against rotated states on one stack, while functional regressions, candidate priors and software variability limit broader claims. Stronger-row recovery, a second seed and strict article-level confirmation must be assessed before finalizing that conclusion. Ordinary replay is a recovery baseline, and shared-history routing is prior art; neither is presented as a new algorithm. The completed final-confirmation tables will determine whether the scoped empirical paper is ready for submission.

## Appendix A Reproduction and accounting

Use frozen package hashes, source revisions, checkpoint SHA256 values and aggregate receipts in`research/phase12/`. The main model has48 Mamba2 layers, residual width1024 and original state dimension128; heads, expanded width andD are unchanged. Asset/configuration fingerprints pin padding, tied embedding/readout and library versions. Provide independently authorized assets or rebuild the cited public fixtures; hashes are not a substitute for asset access. This repository exports public code, aggregate numbers and provenance receipts, not model weights, adapters, raw prompts or machine logs.

The approved frozen-source runner never synchronizes editing code into an active experiment. Training/quality may share a GPU with safe measured headroom; formal timing requires a quiet window and never terminates external work. Cumulative GPU-designated process wall, simultaneous wallclock, teacher component time, CPU admission waits and interrupted runs are reported separately. They are not interchangeable with GPU-exclusive hours.

The first auxiliary memory/replay bank confounded labels with fact load. Preserve the completed control and interrupted pilot, count their costs and do not relabel them as confirmation. A separately frozen orthogonal bank and fresh seed12107 replace this known data shortcut before BAL confirmation. The source-overlap repair likewise retains the initial fixture and outputs rather than stitching them into final statistics. Every failed, superseded, unrun and blocked condition appears in the failure/evidence records.

## Appendix B Shared-history computation

Tree Training already covers differentiable recurrent parent routing and causal-convolution history. The inherited2048-history/8-future comparison passes unclipped-gradient and optimizer gates: shared updates take2.681s with18.322GiB versus6.594s/8.331GiB for per-layer checkpointing. This is a measured time–memory tradeoff, not uniform dominance or complete online-teacher throughput. The256/16 and1024/16 shared gradients have relativeL2 errors2.58e−5 and4.76e−5 and fail the unchanged2e−5 gate despite allclose. Their timings remain diagnostic. No new shared-training algorithm or separate paper is developed.

## References

See [the bibliography](references.md), [Phase12 novelty audit](../research/phase12/LITERATURE_NOVELTY_AUDIT.md), and the historical Phase11 shared-training audit for primary sources, exact versions and implementation scope.
