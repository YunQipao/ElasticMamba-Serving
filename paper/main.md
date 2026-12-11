# What Survives State Compression? A Matched-Training Study of Native and Rotated Selective State Space Models

Complete Phase11 working draft. Experimental status, source fingerprints and scoped decisions are recorded in `research/phase11/`. The primary quality/resource confirmation and retention controls are complete; BLOCKED and UNTESTED extensions remain explicitly identified. This draft is not submission approval.

## Abstract

Selective state-space models encode a history in recurrent states whose size affects deployment memory. Coordinate pruning produces physically narrow states without online rotation, while balanced subspaces preserve different functional directions at additional execution cost. We study whether matched recovery makes these alternatives equivalent across functions. On 640 new passage/document clusters, a 370M native rank 96 model scores 68.28% in complete-answer ranking versus 69.06% for equally trained BASS96. Both domain comparisons satisfy a predeclared −5 pp noninferiority margin, while comparison with adapted Full remains inconclusive in the weaker domain and open-answer equivalence is not established. The native model uses 24.25% less active cache than FP32 Full128; three-process replication reduces Graph request time versus BASS by 12.03% and 7.09% at the two principal batch16 shapes. Rank64 recovers supervised QA strongly but retains LAMBADA and function-specific recall deficits. Matched capability replay and shared-history controls distinguish training forgetting from compression loss and established reuse mechanisms from new contributions. The findings characterize which functions survive state recovery and delimit task-specific quality/resource claims.

## 1 Introduction

A Mamba model has constant-size recurrent memory with respect to context length, but its physical state can still be expensive across batches and concurrent requests. Reducing state dimension preserves the model's residual and internal computation widths while shrinking stored recurrent tensors. Coordinate selection and rotated subspace projection are practical ways to realize this change.

A quality comparison is difficult when one compressed model receives task-specific training and another remains unadapted. A resource comparison is similarly difficult when effective rank, physical cache shape and online basis computation are conflated. We therefore match recovery costs and bind every runtime measurement to the exact checkpoint used for quality assessment.

We ask three questions. First, can a native low-dimensional state achieve a useful task-specific quality and resource point against equally trained rotation? Second, does adaptation recover the functions absent from its supervision, or does it forget functions that Full also loses? Third, does shared-history training have a competitive resource advantage after accounting for established reuse mechanisms and low-memory training controls?

Our contribution is a reproducible empirical study. Physical coordinate deletion, KD, balanced rotation, rank allocation and differentiable prefix routing have existing precedents. We report independent confirmation, strong matched baselines and negative outcomes, rather than treating these components as new algorithms.

## 2 Related work

GHOST uses forward controllability and observability to select state coordinates. BASS constructs balanced subspaces, and SPAR allocates layer ranks from spectral contributions and retrieval constraints. SPARE provides compact recurrent updates in hybrid models. CompreSSM studies in-training reduction, and Minitron-SSM combines structured pruning with recovery distillation. These works establish the mechanism baseline for our comparison.

ElastiLM reorganizes Transformer submodels for elastic request objectives, while MatMamba jointly trains nested Mamba2 dimensions in language and vision models. Our experiments retain fixed computation width and examine independent recurrent-state configurations; they do not claim shared multi-width model training or request scheduling. [ElastiLM](https://arxiv.org/abs/2409.09071), [MatMamba](https://arxiv.org/abs/2410.06718).

Distill and Replay, InsCL and Recall with Reasoning motivate old-function retention and targeted memory supervision. We use ordinary CE/KD and bounded replay to diagnose forgetting. Improvements shared by Full and compressed models are interpreted as recipe improvements.

SCBench motivates distinguishing independent requests sharing a history from sequential dialogue. Tree Training v5 provides differentiable parent-state routing, ancestor convolution history and state gateways. Prefix Sharing likewise reuses common prefixes under equivalent objectives. We evaluate an adaptation of those mechanisms and compare its cost to activation checkpointing and gradient accumulation.

Mamba2's SSD formulation supplies the scalar-within-head recurrence studied here. Quamba2 reduces numerical precision with offline reordering and grouped input quantization, providing an important competing resource axis. MRQA supplies a common format for source-generalization evaluation; our shortened windows and candidate-ranking adaptation differ from its official task. We do not claim to reproduce the published Quamba2 speedups or MRQA system scores. [Mamba2](https://arxiv.org/abs/2405.21060), [Quamba2](https://proceedings.mlr.press/v267/chiang25a.html), [MRQA](https://aclanthology.org/D19-5801/).

## 3 Models and matched recovery

For each head, write the state recurrence as H_t = a_t H_(t−1) + u_t b_t^T, with readout H_t c_t and the preserved D skip. Here H has head-channel by state-coordinate shape, and u absorbs the input-dependent write scaling. Retained rank r denotes the state-axis dimension, not the empirical matrix rank of H or a theoretical minimum memory capacity. Mamba2 shares a scalar transition across the head's state coordinates. For fixed orthonormal Q, H_t Q follows the corresponding low-rank recurrence. Its readout approximates the original by H_t Q Q^T c_t.

A coordinate Q permits physical slicing of B/C projection rows and depthwise convolution channels. A dense Q is applied after Conv/SiLU. Moving an arbitrary dense Q across that nonlinearity is not an equivalent transformation. Native recovery therefore learns the selected B/C rows and convolution parameters, while the matched rotated model retains its explicit basis operation.

The study preserves heads, D, residual dimension and internal width. Each experiment is a separate fixed-rank model; no shared multi-rank parameters, mid-request switching or Serving benefit is claimed. At a given rank, native, rotated and adapted Full update the same number of parameters. Within each recipe, models share AdamW settings, the same frozen Full teacher, CE/KD coefficients and input schedule. Replay recipes deliberately change their designated supervision slots while retaining a common language anchor and matched total supervision. The R0/R05 supplement additionally matches context shapes and teacher microbatches. Different ranks have different parameter budgets, so cross-rank recovery differences are interpreted together with their matched Full controls.

The primary native initializer orders original coordinates by the inherited BASS spectral proxy, summing squared basis entries weighted by nonnegative spectral values. It is not the official GHOST2 initializer. The separately frozen GHOST2-statistic adaptation supplies a stronger coordinate-selection reference. Both initializations are identified throughout, including their different checkpoint hashes; their quality and timing results are never interchanged.

The rotated baseline uses the inherited empirical `q_dt` basis and this project's post-Conv/SiLU execution, followed by matched recovery. BASS/SPAR labels denote mechanism-level adaptations with frozen local calibration, not complete reproductions of their published calibration corpora, training recipes and evaluation suites. The protected SPAR timing reference uses a fixed actual-byte layer plan and is not newly trained on the primary recovery data.

The controlled inference stack stores weights, recurrent states and outputs in FP32, and inherits the documented SSD numerical correction that accumulates/subtracts the transition prefix in FP64 before FP32 exponentiation and recurrence. This same correction is used for compared Full and compressed layouts. Native API denotes the execution interface, not an unmodified stock-kernel benchmark. Precision-corrected timings do not establish peak performance of a stock lower-precision deployment.

State-axis compression leaves most network weights intact. Its percentage reduction in recurrent cache is therefore not a percentage reduction in model weights or end-to-end computation. Runtime accounting separately measures the merged network tensors, basis buffers, Conv/SSM state, allocator peaks and request latency.

## 4 Experimental design

Mamba2-370M is primary and 130M supplies a separate scale test. Training uses frozen language and natural QA fixtures inherited from the earlier stages. New confirmation documents come from Natural Questions and TriviaQA after excluding previous document clusters, questions and text shingles. Candidate distractors occur in the same document and match answer token length and lexical type. Mean complete-answer conditional log probability determines the ranking. This is a local diagnostic, not official open QA evaluation.

The article window is fixed before checking answer availability and capped at 208 tokenizer tokens. NQ histories range from 65 to 208 tokens (median147.5), while TriviaQA histories range from 154 to 208 (median208). Accepted complete answers contain1–8 and 1–6 tokens respectively. This selection measures short-context answer ranking among span-matched distractors; it is not representative long-document QA or a test of all answer lengths. Request timings at 128/128 and 512/64 are fixed-length model-execution probes on the same checkpoints, not evidence of verified QA quality at every timed context length.

The MRQA NQ release contains passage text and questions without original article identifiers, URLs or titles. Its frozen cluster key uses the normalized initial24 words, together with observed16-word shingle exclusions. TriviaQA supplies document IDs. The reported 320 units per domain are frozen operational document/passage clusters. A post-hoc original-source join maps NQ to 315 articles, including ten articles overlapping prior evaluation or explicit QA training. Appendix D reports article-cluster and overlap-excluded sensitivity without replacing the frozen result. TriviaQA source IDs still do not certify independence of all underlying pages.

Phase 11 freezes the existing rank 96 native, BASS and adapted Full checkpoints at 1,057,624 supervised positions. Each domain contributes 320 new operational document clusters. Two references across two domains define four primary noninferiority tests with a −5 percentage-point margin and simultaneous cluster-paired intervals. Open greedy EM/F1 on 128 documents per domain is secondary. Correct, absent, unrelated and counterfactually edited passages test source information use and candidate priors.

The six recall endpoints cross color, number and relationship with near/far distance. They use four-way single-token choices (including single-digit number labels), separately from the natural QA complete-answer and open-generation endpoints. Training, development and confirmation use separate fact families and surface templates; the final recall bank intentionally retains the historical task format with new families. Values can overlap across these pools, as disclosed in Appendix C. Repeated loads and queries are aggregated within independent families. Full ability is checked against chance. We retain general deployment thresholds while permitting a narrower QA-specific result.

The frozen synthetic generator queries the first record among4 or12 facts and moves a repeated filler before or after those facts. The sequential-gold condition appends a question and reference answer about the second record before returning to the first. Its answer is deliberately different from the target answer, so the preceding response can eliminate a candidate. Sequential results are secondary; the six primary memory gates use independent requests. These tests measure controlled first-record retention and interference, not arbitrary-position MQAR or free-running dialogue.

## 5 Quality and resources

### Historical frozen evidence

On the Phase 10 256-document holdout, the 370M rank 96 native and equally trained BASS score 71.88% and 71.09% in complete-answer ranking. The adjusted paired difference is +0.78 pp [−2.34,+4.30]. Adapted Full scores 71.88%. Open EM and per-domain uncertainty are separately reported.

The same native checkpoint uses 39,469,056 bytes of active Conv+SSM cache per session, compared with 39,518,208 for BASS96 and 52,101,120 for adapted Full. Three interleaved independent processes per layout and batch pass FP32 and Graph gates. Native Graph request time is lower than BASS by 12.74%, 11.82% and 7.28% at batches1/16/32. Eager execution does not show a consistent advantage over adapted Full. These conclusions are scoped to actual measured kernels and tasks.

### Independent confirmation

| Model | NQ ranking | TriviaQA ranking | Macro ranking | NQ open EM | TriviaQA open EM |
|---|---:|---:|---:|---:|---:|
| Native96 | 80.625 | 55.938 | 68.281 | 18.750 | 36.719 |
| Matched BASS96 | 81.250 | 56.875 | 69.063 | 20.313 | 35.938 |
| Matched adapted Full128 | 81.875 | 58.438 | 70.156 | 17.969 | 39.844 |

All entries are percentages. Ranking uses 320 operational clusters/domain, open EM 128/domain.

The independent confirmation contains 320 new operational document/passage clusters from each source. Native96, matched BASS96 and adapted Full rank 68.281%,69.063% and 70.156% correctly on average. Native−BASS differences are−0.625 pp [−3.750,+2.500] on NQ and −0.938 pp [−4.062,+2.188] on TriviaQA. Both meet the frozen −5 pp margin. Native−Full differences are−1.250 pp [−4.688,+2.188] and −2.500 pp [−5.625,+0.625]. Thus three of four domain/reference comparisons pass, while Full noninferiority remains unconfirmed on TriviaQA. The macro interval cannot replace that endpoint.

Open generation uses 128 hash-selected document clusters per domain from the same bank. Native/BASS/Full open EM is 18.750%/20.313%/17.969% on NQ and 36.719%/35.938%/39.844% on TriviaQA. The Native−BASS NQ interval and Native−Full TriviaQA interval both extend below−5 pp. The confirmed task scope is complete-answer ranking against matched BASS, with open-answer uncertainty disclosed.

Original pretrained Full scores 75.938%/37.500% ranking and 9.375%/22.656% open EM on this same bank; its macro ranking is56.719%. Adapted QA improvements therefore coexist with independent memory forgetting.

A separately predefined GHOST2-initialized native96 baseline reaches 70.313% macro ranking on the same new bank. Its domain differences versus adapted Full are+1.250 pp [−1.875,+4.480] and −0.938 pp [−3.750,+1.875] under a secondary six-contrast correction. Its improvement over the historical-spectrum native initializer is not established as superiority. This comparison does not replace the primary four-test outcome, and its open-answer and memory limits remain separate.

Native96 gains23.125/15.625 pp from correct versus absent articles on NQ/TriviaQA. No-article ranking remains57.500%/40.313%, so passage use coexists with substantial question/candidate priors. The benchmark therefore supports a scoped article-conditioned ranking comparison, not a pure measure of retained historical information.

Both-original-and-edited success is95/314 and 85/318 for native96,86/314 and 85/318 for BASS96, and 93/314 and 90/318 for adapted Full. The edit swaps literal answer mentions and is not an official natural QA test. The other-passage control matches length and excludes answer aliases, but it is not guaranteed semantically unrelated or from another underlying article. Native's correct-minus-absent95% paired intervals are [17.19,29.06] pp and[10.94,20.31] pp. The controls support some context use without establishing a between-model mechanism advantage.

The secondary native−BASS article-benefit interaction is +1.25 pp [−2.50,+5.00] on NQ and −1.56 pp [−4.38,+1.25] on TriviaQA. Native and adapted Full have identical no-article TriviaQA accuracy, but the native article-conditioned benefit is2.50 pp lower [−5.31,0.00]. These control comparisons do not show a representation-specific context-use advantage, and article removal also changes the input trajectory.

### Performance reproduction

Execution probes use identical seeded random teacher-forced token streams across layouts within a round. The Graph request measurement uses Eager Prefill followed by captured Graph Decode. The recorded first-request field is the first timed request at that shape after numerical validation; it does not include process startup, model loading or a completely cold runtime. CUDA caches allocate four Conv positions, whereas the FP32 reference recurrence retains only the three previous inputs. Reported physical cache savings use the CUDA allocation consistently.

The 90 primary independent processes pass all numerical, Graph, input-fingerprint and eight-document probability gates in observed single-context windows. At the two prespecified batch16 Graph shapes (Prefill/Decode128/128 and 512/64), Native96 reduces request time relative to matched BASS by 12.03% [10.55,13.04] and 7.09% [5.17,8.74]. The intervals here are observed process ranges of round-paired reductions, not confidence intervals. Both satisfy the frozen practical5% criterion with positive savings in all three rounds.

| Batch16 Graph shape | Native96 request ms | Matched BASS96 request ms | Faster Full request ms |
|---|---:|---:|---:|
|128/128 |708.43 [699.11,711.80] |803.99 [795.79,805.32] |745.85 [727.20,748.95], Packed |
|512/64 |737.07 [712.87,745.84] |786.48 [781.13,793.28] |759.81 [753.66,767.48], Native API |

Cells show medians and observed ranges across three processes. Ratios are summarized after pairing rounds, so they need not equal ratios of these medians. Relative to the faster median Full backend, native reductions are4.56% and 2.99%; this is a timing comparison and does not establish same-quality Full equivalence. Native/BASS unique deployed weights and packed buffers are1,461,614,592/1,476,642,816 bytes, with BASS's2,359,296-byte basis included. Both retain zero adapter bytes after merging. At 512/64 batch16, native/BASS timed allocated peaks are2.543/2.594 GiB, but lifetime validation/initialization peaks are7.202/5.941 GiB. The current native conversion harness therefore has a higher process-lifetime peak; smaller active state is not a claim of uniformly lower loading or peak memory. Cache falls24.25% against FP32 Full but only 0.124% against BASS96. The complete Eager/Graph matrix, TTFT, TPOT, throughput and allocator accounting are reported separately.

![Independent-process execution matrix](../research/phase11/figures/resource-reproduction.png)

The fixed protected SPAR reference lacks matched recovery and is not a same-quality control. A same-A100 Torch2.4/CUDA12.1/Mamba2.2.2 compatibility port passes all12 formal processes after a guarded import-only utility fallback. Its512/64 batch16 Graph reduction against BASS is4.912% [4.898,4.919], positive but below5%; the practical effect size is not software-stack-invariant. Cold compilation/preflight takes591s. The original failed old-stack attempt is retained, and no second-GPU hardware result is inferred. Pause payload compression is not active recurrent quantization. Under a separately frozen1 GiB active Conv+SSM reservation, real allocation admits27 native/BASS96 slots versus 20 FP32 Full slots. At 512/64, native Graph all-token throughput is5.03% [3.83,5.03] above same-budget BASS and 12.37% [9.46,15.17] above the faster Full backend at its permitted batch. These process ranges are not confidence intervals. Weights, Graph pools and workspace are outside this reservation, and the probe is not a whole-device maximum, serving goodput or confirmed same-quality Full advantage.

## 6 Function-dependent recovery and forgetting

At rank 64, 262k native recovery raises historical QA ranking from 48.83% to 71.88%, but LAMBADA remains90/192 compared with 110/192 for matched Full. Native64 has 48.49% less active cache and lower request cost, yet near sequential recall is 25.87 pp below equally trained BASS64. A task-specific recovery curve therefore does not establish general replacement.

In the 130M controls, adapting Full reduces near color recall from 74.48% to 27.08%. Some regression originates in training, beyond compression alone. In matched 262k function experiments, joint QA/reconstruction supervision leaves native96 continuation and reconstruction NLL gaps at both scales. QA-supervision interactions have opposite signs across the two scales and different initial coordinate orders, limiting a universal capacity explanation.

On 288 new Phase 11 fact families, the 370M B-adapted Full scores 84.38% in near-color recall versus 92.71% for original Full, a paired difference of −8.33 pp [−16.67,−1.04]. It simultaneously improves several other functions. P10 sequence replay raises Full near-color recall to 91.15% and native96 from 77.60% to 89.58%. The native increment is +11.98 pp [+5.73,+18.75]; Full improves by +6.77 pp [+2.08,+12.50]. These are six-endpoint-adjusted intervals within each contrast, not correction across all recipes. Native−matched BASS narrows from −12.50 pp to −3.13 pp, but its P10 interval [−9.38,+2.78] does not establish noninferiority. Ordinary replay therefore provides a useful function-specific recovery control without proving a new compression-specific algorithm.

The exact primary1M checkpoints show the same tension on the new288-family bank. Native96 and adapted Full both score76.56% near-color recall, compared with original Full92.71% and BASS90.63%. Native−original Full is−16.15 pp [−26.74,−6.25], adapted Full−original Full−16.15 pp [−26.56,−6.77], and Native−BASS−14.06 pp [−22.40,−6.77], using six-endpoint correction per contrast. Native near relation is66.67% versus adapted Full85.42%. These same-checkpoint failures delimit the scoped QA/resource operating point; ordinary recovery does not make it a general substitute. On the inherited23-source-cluster language diagnostic, primary native ΔNLL is+0.01621 [−0.00199,+0.03572] versus original Full, with six-contrast correction. Native and original Full both score109/192 on LAMBADA, but the paired interval[−5.21,+5.21] pp does not establish the−5pp margin. These historical diagnostics are not a new blind language confirmation. The separately seeded262k recovery matrix is not a same-seed1M learning curve.

A separate historical 130M CoQA evaluation with reference prior answers gives native96−matched BASS96 open EM of −5.83 pp [−10.09,−2.17]. This is not the new Phase 11 confirmation. It supplies an additional natural multi-turn counterexample to inferring open or conversational equivalence from candidate ranking.

![Matched recovery changes by memory function](../research/phase11/figures/recovery-function-map.png)

Original Full fails the chance-floor requirement on both number endpoints and far relation in this historical-format bank. Those columns cannot support a preservation claim. Capability varies markedly across formats, and calibration improvements are not substituted for independent confirmation.

In the separately frozen answer-position supplement, Native96 near-color recall rises from 69.27% to 98.44%, a paired increment of 29.17 pp [19.79,39.06]. Matched Full improves from 80.21% to 100.00%. Among178 load conditions originally correct for pretrained Full, native R0 retains132 while R05 retains all 178, introduces no new errors and additionally corrects11 cases. The inferential unit remains96 fact families, not178 independent cases. Ordinary replay therefore repairs substantial training-related loss in both Full and compressed models.

![Matched answer-position recovery](../research/phase11/figures/answer-replay-functions.png)

Intervals adjust the six endpoints within each R05−R0 contrast. The separate102-comparison sensitivity below is more conservative and is not substituted into this figure.

The same recovery does not make every function equivalent. R05 Native−BASS is+9.38 pp for far color,+10.42 pp for far relation and−13.02 pp for far number. A post-hoc sensitivity over all 102 named independent-request contrasts and interactions, using one million joint cluster resamples, gives[1.04,19.27], [2.60,20.83] and[−23.44,−4.17] pp respectively. The original six-endpoint intervals and gates remain unchanged. Full is initially below the ability requirement on several of these tasks, so these comparisons characterize learned functions rather than reliable preservation of every pretrained capability. Near/far also move filler around the facts and are not a pure causal manipulation of forgetting time.

Historical language checks show no material R05-versus-R0 penalty, but Native R05 NLL exceeds BASS by 0.02954 [0.01991,0.03960] and its LAMBADA difference from matched Full is−3.13 pp [−7.81,1.56]. On the secondary128-cluster/domain bank, native R05−R0 ranking changes+2.34 pp [0.00,5.47] on NQ and−3.13 pp [−7.03,0.00] on TriviaQA (two-domain correction per contrast). Native R05−BASS TriviaQA is−1.56 pp [−7.81,4.69], leaving that ranking noninferiority unconfirmed. Open TriviaQA EM changes40.63% to 34.38% on only 32 documents. The memory repair is therefore not a proven free improvement across QA. In the fixed84/680 Full calibration curve, R05 recall is already96.01% at 84 and 96.88% at 680; this ceiling does not justify automatic longer-budget expansion. These262k GHOST2-initialized checkpoints are distinct from the primary1M timing models. Their functional gains are not combined with another checkpoint's latency. Rank64 answer-position replay remains untested under the bounded budget; its ordinary B/P10 million-position controls provide a different recipe boundary, not the final limit of 64-dimensional learning.

## 7 Shared-history training

Phase 10 shared-history computation reduces peak training allocation by 68.65% and update time by 49.19% for 256-token histories and 16 futures, while two-future updates remain slower. The previous comparison establishes a shape-dependent implementation tradeoff.

The stronger controls change the interpretation of the earlier memory gain. At 2048 history tokens and 8 futures, all four feasible methods pass the original unclipped-gradient and optimizer gates in an observed single-context process:

| Method | Student update s | Peak allocated GiB |
|---|---:|---:|
| Gradient accumulation |20.876 |15.570 |
| Checkpoint + accumulation |33.479 |4.038 |
| Per-layer checkpoint |6.594 |8.331 |
| Shared history |2.681 |18.322 |

Shared is59.34% faster than per-layer checkpointing but uses 119.93% more peak allocation. This is a measured time–memory tradeoff, not uniform memory dominance. Whole-model checkpointing and independent batching OOM. The teacher is cached separately; these are three successive student updates in one process, not three independent-process timing replications or complete online-teacher training throughput. Each future contributes four targets, and duplicated prefixes do not inflate the effective-work denominator.

At 256/16 and 1024/16, shared relative gradient L2 errors are2.58e−5 and 4.76e−5 despite allclose and optimizer-update agreement. They fail the unchanged2e−5 gate; their timing values remain diagnostic. The 2048/8 shared error1.49e−5 passes, and per-layer checkpointing passes at 8.30e−6. A tested branch count is not a global capacity maximum. Multiple-document batching and a new optimal scheduler are untested. Tree Training covers the state-routing mechanism, so the result remains an appendix rather than an independent algorithm paper.

## 8 Limitations

The primary models are small pretrained Mamba2 checkpoints with scalar-within-head transitions. We do not extrapolate arbitrary state rotations to coordinate-specific-transition SSMs. Document clustering follows source identifiers where available, normalized source-prefix proxies and observed-text shingle exclusions. Local candidate ranking does not imply open-answer or dialogue equivalence. The available open-answer sample may lack power for a 5 pp per-domain margin. Prior test fixtures are historical diagnostics, while independent confirmation remains frozen. The calibration distribution and FP32 reference implementation differ from complete official GHOST reproduction. Training parameter counts match within rank but differ across ranks. Reducing native state dimension also reduces the pre-nonlinearity B/C feature width and selected adaptation budget; a recovery gap does not isolate stored-state capacity alone. BASS retains128 pre-nonlinearity B/C channels, while native96 physically retains96. Matched Full and BASS update the same selected-row budget, rather than all 128 B/C coordinates. Equal parameter counts do not imply identical function classes or individually optimal recovery recipes. A100 measurements and Graph-specific benefits do not establish hardware universality. BF16 and Nsight counters remain blocked. The primary inherited checkpoint uses seed10101, sequence replay uses 11101 and answer replay uses 11103; recipes and initializers are not fully crossed over independent seeds. Fixed-checkpoint confirmation does not establish recovery-seed robustness. All unrun and failed conditions are reported. An observed rank64 deficit is a boundary of the tested initialization, data and recovery budget, not a fundamental minimum state dimension.

## 9 Conclusion

The current evidence supports a task-scoped native state operating point against a matched rotated baseline and demonstrates uneven recovery across memory functions. Independent ranking confirmation and retention controls delimit that claim; checkpoint-bound resource reproduction confirms two scoped Graph operating points against matched rotation. Shared-prefix execution is evaluated as an auxiliary implementation with explicit prior art.

## Appendix A Reproduction

Use the frozen commit, model and basis fingerprints, compiled-document receipts and exact checkpoint hashes in the Phase 11 source ledger. Run each inference process with a fresh model and cache. Record CUDA occupancy and contention before and during formal timing. Training jobs may coexist when measured peak plus safety margin fits current free memory. Count cumulative process time separately from elapsed wall time. Raw prompts, model weights, adapters and machine logs remain in their authorized execution environments. This draft distributes source, configurations, provenance hashes and aggregate numeric results rather than the trained checkpoints. Reproduction requires authorized input assets or rebuilding the cited public-data fixtures; hashes alone are not a substitute for asset access.

The primary pretrained configuration has 48 Mamba2 layers, residual dimension 1024 and configured vocabulary size 50,277, with tied embedding/readout, RMS normalization and FP32 residual accumulation. Library padding and kernel defaults are pinned through the model-config fingerprint and runtime versions. State compression changes the B/C state axis while preserving the residual and expanded computation widths. The published source ledger distinguishes pretrained checkpoint-file bytes from converted FP32 tensor storage and saved trainable-weight artifacts. Adapters are merged into runtime tensors; these artifact files are not exported full-model checkpoints.

The official370M W8A8 reference uses 25,608,192 bytes of active eager cache (FP16 SSM and INT8 Conv), less than FP32 native96. Its unmatched pretrained QA ranking is 54.844% macro on the new bank. We report this quality/resource tradeoff without treating it as a matched-training baseline or claiming a global Pareto advantage. The official embedding requires contiguous token buffers; a strided language-only input failure is retained and separately corrected. Corrected language NLL is 2.95090 over 64 historical segments (equal-source-cluster mean2.92682), and LAMBADA is 97/192. These historical diagnostics do not replace the independent QA result.

All native-versus-Full cache reductions quoted in the primary experiment use FP32 for both recurrent implementations. They do not demonstrate a memory advantage over a lower-precision Full model: the executable quantized reference already provides a counterexample to that broader claim. Its different precision, pretrained weights and lack of matched recovery prevent assigning its QA gap solely to quantization. A matched-recovery quantized baseline remains outside the confirmed claim.

## Appendix B Statistical reporting

Aggregate all queries of a document or fact family before resampling. Use domain-stratified paired cluster bootstrap. Report point estimates, simultaneous intervals, weakest-domain outcomes and primary noninferiority decisions. Secondary results retain their explicit uncertainty and correction scope. Count the original-correct retained cases, introduced errors and newly corrected cases from aligned outcomes.

## Appendix C Recovery objective and compute denominators

The inherited language-training bank contains five long streams totaling680,198 tokens. The shared natural-task fixture contains 640 SQuAD records in 338 document clusters and 640 NewsQA records in 640 clusters; B and its replay variants sample SQuAD only. At every fourth update, B uses two QA examples, one four-token continuation and one four-token reconstruction. Other updates use language windows. Inherited development QA has 80 document clusters and is not the new confirmation bank. A post-run read-only audit finds no16- or32-token contiguous overlap between the language-training streams and any of the 640 primary or256 secondary confirmation articles. The audit neither removes samples nor excludes pretraining contamination.

Recovery minimizes 0.75 CE + 0.25 KL(p_teacher || p_student), averaged over the explicitly supervised positions, at temperature 1. The teacher is frozen. AdamW uses learning rate 10^−4, default betas(0.9,0.999), epsilon10^−8 and weight decay0.01, with global gradient clipping at 1.0 once per optimizer update. There is no rank-dependent learning-rate change. The matched rank 96 and rank 64 controls update9,483,264 and 6,322,176 parameters respectively. These are selected B/C projection, convolution and bias parameters; the remaining pretrained computation is frozen.

The 680-step experiments supervise263,243 positions. Sequence replay replaces complete128-target suffixes: measured P05/P10 replay supervision is 12,928/27,008 positions, but only 101/211 of these positions are final memory answers. Calling those recipes5%/10% answer supervision would be incorrect. The R0/R05 supplement instead uses 12,750 dedicated single-answer positions, plus248,370 common language positions and 2,123 natural-task positions. R0 replaces each memory answer with a language target of the same context length. Both use2,210 teacher microbatches and 4,455,360 padded teacher input positions. Matching supervised positions therefore does not make the supplement compute-equivalent to ordinary B. The supplement also changes native initialization and training seed relative to the sequence-replay96 matrix; comparisons are interpreted within R0/R05 rather than as an isolated cross-matrix answer-budget effect. Teacher forward time, actual context tokens, peak allocation and total elapsed time are reported separately.

The initial R0 Full96 run takes 3,554.90s under shared-card execution, including 771.12s measured teacher forward time, with 20,645,871,104B peak training allocation. This is an optimization-loop observation after model/optimizer construction under contention, not a portable or exclusive-GPU runtime. The separate process ledger includes startup. Teacher time measures a host section synchronized at its end and can include queued work; forward counts and padded input positions give additional cost denominators. Training-bank values partially overlap confirmation values, while fact families and surface templates are separated. A failure to transfer cannot by itself distinguish low-dimensional capacity from value or format generalization.

The saved recovery artifacts contain trainable weights rather than resumable optimizer state. Conditional1M experiments therefore replay the complete fixed-seed schedule from initialization, preserving the intended AdamW trajectory instead of restarting its moments midway. Their final-checkpoint budget is 1,057,624 positions; campaign cost additionally includes the earlier263,243-position screen. Intermediate84/680 metadata from a single longer run is not counted as additional training.


## Appendix D Source identity sensitivity

The frozen NQ release omits original article IDs. A subsequent join to public original NQ validation metadata maps all 320 primary questions to 315 Wikipedia articles. Seven articles appeared in prior evaluation and four in explicit SQuAD training; excluding their union leaves310 questions from 305 articles. The frozen primary results are preserved. Additional equal-article resampling gives native-minus-BASS ranking differences of-0.635pp [-3.810,+2.540] across 315 articles and-0.656pp [-3.934,+2.623] across 305 source-excluded articles (100,000 draws, alpha=.05/4). These post-hoc estimates do not change the original test or remedy unverified source identity in TriviaQA. They resolve canonical URL/title identity only, not redirects or pretraining contamination.

## Appendix E Completed 64-dimensional recovery

Six 1M-position GHOST2-coordinate native64, BASS64 and matched Full128 trajectories compare ordinary B with sequence replay P10. Native color accuracy rises from 50.00%/61.46% near/far under B to 88.54%/82.81% under P10. Matched replay BASS64 reaches 82.29%/71.35%, while Full reaches 81.25%/78.65%. Native still trails matched Full on several number/relation functions; LAMBADA changes from 101/192 to 99/192 rather than improving. Its language ΔNLL against original Full is0.04067/0.04281. These results show recoverability and a function tradeoff, not a universal64-dimensional capacity limit or general-model equivalence. The 64-dimensional answer-position replay extension is untested. No new64 speed is paired with these checkpoints. On the independent secondary128-cluster/domain bank, native64 B ranks79.688%/64.063%, against matched BASS77.344%/59.375%; the macro difference is+3.516 pp [−0.391,+7.422] under the two-domain-per-comparison correction. P10 native ranks80.469%/61.719%. The 1M comparisons are exploratory and do not replace the frozen262k State64 family. Open generation has only 32 documents/domain and no general-equivalence claim.

## References

Canonical sources are listed in [the bibliography](references.md). Mechanism-level scope and implementation notes are maintained in [the literature audit](../research/phase11/LITERATURE_NOVELTY_AUDIT.md) and [the shared-training audit](../research/phase11/SHARED_TRAINING_NOVELTY_AUDIT.md).
