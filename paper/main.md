# What Survives State Compression? A Matched-Training Study of Native and Rotated Selective State Space Models

**Phase12 completed revision for author review: all frozen article, bounded functional and resource endpoints are reported; no release or submission is implied.**

## Abstract

Recurrent-state compression can reduce active memory while preserving a language model's residual and expanded computation widths. We conduct a matched-training study of native coordinate states and BASS-style rotated states in pretrained Mamba2, including a stronger all128-row rotated recovery control. Five second-seed arms share1,057,624 supervised positions; selected-row and all-row scopes expose9.48M and12.64M trainable parameters. On640 independently sourced articles, State96 candidate-ranking deficits versus rotated models are modest, but several prespecified domain-level−5pp noninferiority intervals remain inconclusive. Separately evaluated open-answerEM meets that margin against BASS for both seeds and the stronger-row control. A prespecifiedState64 comparison passes ranking margins against matchedBASS andFull, while Wikipedia openEM remains inconclusive. Candidate priors explain much of Wikipedia ranking performance, limiting a pure-memory interpretation. Checkpoint-bound execution is assessed separately: activeFP32 cache falls24.25%/48.49% at ranks96/64 relative toFull. Forty-eight clean-process comparisons confirm batch16 Graph reductions of10.40%/5.79% against strongerBASS96 and11.74%/9.81% against matchedBASS64 for128/128 and512/64 requests, with narrower endpoint-specific quality conditions. In separate quality-only checkpoints, ordinary balanced replay improves five of six native complete-answer memory endpoints, but naturalQA retention remains uncertain and teacher processing increases3.516fold relative to the ordinary target envelope. The study contributes controlled evidence on endpoint-dependent recovery and execution cost, with failures and limitations disclosed; it does not introduce pruning, rotation, KD or replay as new algorithms.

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

The rotated baseline in this repository is specifically a **BASS-inspired orthogonal balanced-subspace adaptation**, not a complete reproduction of published BASS/SPAR. Its inherited370M calibration uses2,048 source tokens. It forms a write Gramian from post-convolution B weighted by RMS dt across heads, and a read Gramian from post-convolution C. With PSD roots Lc/Lo and SVD(LoᵀLc)=UΣVᵀ, it takes Q=QR(LcV) and uses the first r orthonormal columns for both writes and reads. The shared orthonormal-prefix construction follows the publishedBASS mechanism in§5.2; the inherited2,048-token calibration differs from its4,096-token setup, and the recovery/runtime code is a local adaptation. We retain the short artifact label BASS for continuity; all128-row recovery is an upper-scope control for this fixed adaptation, not every possible published rotated baseline. Exact source/hash provenance is recorded in the baseline-mechanism receipt.

The native path directly produces the retained coordinates and needs no online dense state basis. The rotated path retains the original pre-nonlinearity B/C channels, then writes/reads a compact state using the fixed basis and equivalent merged projections where legal. Both preserve the full head, residual and expanded widths. Current kernels tile112/96/128 similarly; memory reduction alone is not a latency theorem.

### 3.2 Training matching and stronger baselines

The main recovery uses pretrained frozen Full outputs with CE/KD weights.75/.25, temperature1, AdamW1e-4 and gradient clipping1. The frozen B sampler mixes public-book language targets with natural QA, continuation and cue-based reconstruction from the same training source. All new primary arms use2732 updates and the identical seeded schedule. Final checkpoints are fixed before confirmation;84/680/1366 snapshots are development curves, not confirmation-selected endpoints.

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

The frozen independent article confirmation does not reproduce every planned domain-level noninferiority result. Deficits are small in point estimate, but several simultaneous intervals cross the−5pp margin. Table1 reports the main second-seed endpoints; the first seed uses the same articles and is not additional sample size.

| Model / recovery scope | NQ rank % | Wikipedia rank % | NQ open EM % | Wikipedia open EM % |
|---|---:|---:|---:|---:|
|Original Full|67.188|76.875|10.312|20.625|
|Native96, seed1|71.875|75.312|19.688|31.875|
|BASS96, seed1|72.500|77.188|18.750|28.125|
|Native96, seed2|69.688|76.562|18.125|31.875|
|BASS96 /96 rows, seed2|70.938|76.250|16.562|27.812|
|BASS96 /128 rows, seed2|71.562|76.875|15.937|27.500|
|Full128 /96 rows, seed2|70.938|77.500|20.312|30.312|
|Full128 /128 rows, seed2|71.250|78.438|20.000|29.688|

For seed1, native−BASS ranking is−0.625pp [−4.375,+3.125] on NQ and−1.875pp [−5.625,+1.562] on Wikipedia. For seed2, these effects are−1.250pp [−5.938,+3.438] and+0.312pp [−3.438,+4.062]. Against all128-row BASS, seed2 differences are−1.875pp [−6.250,+2.188] and−0.312pp [−4.062,+3.438]. Thus neither seed establishes the planned two-domain native/BASS statement on this new cohort, and the stronger-row comparison remains inconclusive. These intervals do not establish inferiority beyond5pp either. The first seed versus matched Full passes both domain margins; the second does not on NQ. Macros and secondary endpoints cannot replace the prespecified domain requirement. The older Phase11 success remains a valid historical result under its own cohort/provenance limitations, not a substitute for this confirmation.

The original Full reference ranks67.188%/76.875% with the correct article, versus49.062%/75.000% without it. New Native96 ranks69.688%/76.562% with the article versus50.625%/75.625% without. Wikipedia candidate/question priors therefore explain most absolute ranking performance; NQ exhibits a much larger descriptive context effect. Only15.56%/16.09% of eligible Original Full cases answer both the true and literal-counterfactual histories correctly, versus23.49%/20.19% for newNative. Such edits are a local responsiveness control, not proof of semantic counterfactual understanding. Reference-answer histories, answer-length strata, original-correct retention and new errors are retained in the aggregate record.

On its separately intervalled secondary endpoint, native openEM satisfies the−5pp margin versus BASS in both domains for both seeds, and versus the second-seed all128-row control. The all-row differences are+2.188pp[−1.875,+6.562] on NQ and+4.375pp[−0.312,+9.062] on Wikipedia. The corresponding macro difference is+3.281pp[+0.156,+6.562], a secondary signal on the same articles rather than a new primary hypothesis. Native versus matched Full NQ openEM remains inconclusive. This endpoint-specific success does not turn the joint primary ranking confirmation into a pass.

Open generation is measured on320 articles/domain, independently of candidate ranking. Its percentages above must not be presented as official open QA or borrowed rank noninferiority. Candidate casing/whitespace and short base-model generations impose additional limitations. No test sample, checkpoint or margin is changed after receiving these outcomes.

![Article-paired complete-answer ranking confirmation](../research/phase12/figures/article-ranking-confirmation.png)

### 5.2 Checkpoint-bound execution

Every timing artifact binds its exact adapter/checkpoint SHA, quality output and fixture. Timed request streams are identical seeded teacher-forced tokens at fixed Prefill/Decode lengths, rather than complete free-generation QA latency. Adapter tensors are merged; weights, basis buffers and runtime caches are counted separately. Weights and persistent Conv/SSM states areFP32. All compared Native/Packed backends inherit the same FP64 transition-prefix accumulation repair; this is not an unmodified-stock-kernel claim. Correctness requires both FP32 allclose(atol.002,rtol.0002) and relativeL2≤2e−5 on logits and allConv/SSM states, Prefill/Decode and Graph/Eager, plus eight-document answer-probability checks. Top1 agreement is insufficient. BF16 and Nsight counters retain their historical blocked status.

Phase11's90 accepted independent processes are reused rather than rerun or pooled. For the historical seed at batch16, Graph request reductions against matchedBASS are12.03% for128/128 and7.09% for512/64, positive in all three rounds. Native96 active cache is24.25% smaller than FP32Full and essentially equal to same-rankBASS. The same-A100 older-stack reduction is4.912%, below the frozen5% practical gate, so software-independent practical acceleration is not established. Native conversion can have a larger lifetime peak despite a smaller timed peak.

The new principal grid completes48 fresh processes: eight roles, two request shapes and three interleaved rounds, with all16 conditions accepted. Each binds the exact quality/checkpoint and asset hashes, explicit real-document probabilities, Prefill/Decode and allConv/SSM/Graph metrics; observed context count never exceeds one. No prior90-process observation is pooled into these new ratios.

| Native model / reference | Graph reduction128/128 % [range] | Graph reduction512/64 % [range] |
|---|---|---|
|Native96 / all128-row BASS96|10.398 [7.389,13.567]|5.786 [5.626,8.158]|
|Native96 / faster validFull|2.457 [2.345,6.195]|3.912 [0.657,5.701]|
|Native64 / matchedBASS64|11.739 [10.569,12.122]|9.807 [6.384,11.794]|
|Native64 / faster validFull|11.649 [10.587,13.087]|11.091 [10.747,14.084]|

Reductions are medians of the three round-paired ratios, not ratios of displayed latency medians. Native96 and64 pass the frozen>=5%/positive-all-rounds criterion versus theirBASS references. Native96's2.457/3.912% versus fasterFull does not reach5%; Native64's11.649/11.091% does. Quality scope differs: Native96 satisfies the separate openEM constraint againstBASS while primary ranking is incompletely confirmed; Native64 satisfies its secondary ranking constraint againstBASS/Full while some openEM constraints fail. No statement of universal or joint quality equivalence follows.

| Deployed role | Active Conv+SSM bytes/slot | Unique weight+buffer MiB | Basis MiB, included |
|---|---:|---:|---:|
|PackedFull128|52,101,120|1405.986|0.000|
|Native96|39,469,056|1393.904|0.000|
|All-rowBASS96|39,518,208|1408.236|2.250|
|Native64|26,836,992|1381.822|0.000|
|BASS64|26,935,296|1407.486|1.500|

Runtime adapters are merged and retain zero separate adapter storage. Native96/64 active cache is24.245%/48.491% smaller thanFP32Full, but only0.124%/0.365% smaller than the same-rank rotated counterpart; rotation-removal latency, not large extra same-rank cache capacity, distinguishes native execution here. All TTFT/TPOT, Eager/Graph, throughput, reserved/allocated peaks and source binding appear in the resource report. Timed streams are standardized teacher-forced model requests, not end-to-end four-candidate or free-generationQA services.

Cold costs materially qualify the result. The first principalNative96 process records25.34s to model-ready and295.68s for its first Eager request before validation, versus12.66s for the first all-rowBASS96 request. Persistent compiler caches are shared and the cause is not isolated, so these are harness observations rather than minimal independent deployment-load estimates. They are retained instead of discarding cold outliers. Native lifecycle peaks can exceed BASS/Full even though its timed cache bytes are smaller; allocated, reserved and driver-sampled peaks are distinct. No blanket cold/lifecycle or system-memory advantage is claimed.

![Checkpoint-bound resident resource measurements](../research/phase12/figures/checkpoint-bound-resource.png)


Latencies use the inherited synchronized host perf_counter intervals around model Prefill/Decode, including launch overhead; these are not isolated CUDA-event kernel times. Formal processes use quiet observed single-context windows and interleave layouts across three rounds. Report observed process ranges separately from statistical confidence intervals. The peak counter through the first request also includes model construction. First-process-request instrumentation precedes numerical validation and includes resident conversion/validation parents with shared persistent compiler caches; it is not minimum standalone cold deployment. Module-to-model-ready, first actual request, after-validation timing, lifetime peak and timed peak are separate quantities. The one-GPU study cannot establish hardware universality. QuantizedFull uses a different precision/training comparison, and paused INT8 payload compression is not active recurrent-state quantization.

## 6 Training forgetting and functional recovery

Historical130M Full adaptation reduces near-color recall from74.48% to27.08%. In the exact historical370M primary checkpoints, native96 and adapted Full both show a−16.15pp near-color gap against original Full on the old bank. Compression is therefore not the sole origin of functional regression. Different tasks recover unequally, and some historical Full endpoints fail the chance-floor requirement; those cannot support reliable preservation claims.

The earlier answer-positionR05 supplement raises native96 near-color recall from69.27% to98.44%, but far numbers and some naturalQA remain deficient. Its padded teacher cost is approximately7.7times the relevant union-envelope ordinaryB reference, so equal supervised-target counts do not imply equal compute. Those checkpoints are distinct from the main1M quality/resource artifacts.

The replay checkpoints are separate from the B-seed12101/rank96 and P10-seed11101/rank64 artifacts used in formal resource measurements. No formal latency or same-quality Pareto benefit is assigned to BAL merely because it has the same physical rank. The bounded new comparison uses ordinary balanced answer replay and a length/target-envelope-matched language replacement control, across native96/BASS96/Full. The frozen endpoint is680 updates and263,243 targets per arm, with no automatic1M expansion. All six corrected arms finish the fixed endpoint. Native96 R0→BAL changes near/far colors from42.19/41.41% to58.59/62.50%, numbers53.91/50.00% to65.63/71.88%, and relations43.75/44.53% to51.56/60.94%. Under the eighteen-contrast family, five native intervals exclude zero; near relations remain uncertain. Full improves by7.81–17.97pp across point estimates and BASS by4.69–15.63pp. These improvements across representations support ordinary replay as a functional-training solution, rather than a new state-specific loss. At nativeBAL, correct-history advantage over unrelated histories is25.78–48.44pp with all separately corrected lower bounds positive. On the fixed64-article/domain supplement, nativeBAL−R0 ranking changes are0.000pp[−6.250,+6.250] onNQ and−1.562pp[−9.375,+4.688] onWikipedia (six-contrast correction). The−5pp retention condition is not confirmed despite small point changes. OpenEM changes are0/+1.562pp; zero empirical-bootstrap width where all64 differences vanish cannot establish population identity. Replay processes1,606,658 padded teacher positions in2,720 forwards per arm,3.516times the teacher positions and4times the calls of the ordinary680-stepB envelope. These costs and uncertainty prevent a free, universal repair claim. Development trends are evaluated separately and do not select endpoints. Conditional preservation and new learning also differ: native far-number retention of Original Full-correct cases rises53/59→59/59 while newly correct cases rise11→33; near-relation retention falls43/50→42/50 despite higher total accuracy. These counts use the same paired families, not additional samples. Question-agnostic majority answers already yield41.80%,47.66% and49.41% for colors,numbers andrelations, respectively; merely exceeding25% is insufficient evidence of queried-record retrieval.

The fixedP10-native64/BASS64 comparison passes the prespecified secondary candidate-ranking margin in both sources: native71.562/76.562% versus BASS69.375/77.500%, paired differences+2.188pp[−2.812,+7.500] and−0.938pp[−4.688,+2.812]. Native versus matched Full ranking also passes both margins. OpenEM17.500/27.812% versus BASS15.312/30.625% leaves Wikipedia noninferiority unconfirmed:−2.812pp[−6.875,+1.250]. Thus64 can support a narrower ranking endpoint if exact-checkpoint resources pass, not general open-answer equivalence. The correction andP10 recipe/initializer/seed differ from primary96; acceptance differences do not imply that64 intrinsically outperforms96.

On new complete-answer tasks, Native64P10 near/far colors are42.97/42.97%, numbers52.34/46.09% andrelations36.72/42.97%. Original Full is also weak, and majority-answer priors are competitive. This suite changes values, answer tokenization, random queried records and surface form relative to historical88.54/82.81% single-token color scores; it does not isolate a capacity effect. Historical LAMBADA99/192 versus Original Full109/192 remains a separate functional gap. No new64 replay trajectory is trained. Exact-checkpoint execution results are reported separately.


We do not infer gradient conflict merely from accuracy tradeoffs. The development probe measures B/C andConv gradient cosines/norms and actual losses after one fixed QA update, restoring parameters between independent bundles. The initial reconstruction prompt was semantically invalid and is excluded; its correction is separately evaluated. The corrected two-seed CE-only probe uses the same16 independent development bundles in native96 and matched Full. Median QA–color/number/relation gradient cosines are mostly positive; continuation is weakly negative, with native medians−0.0109/−0.0142 across the two seeds. Corresponding one-step true CE changes are recorded rather than inferred from cosine alone. This local CE probe does not establish conflict under the full recovery objective or a compression-specific cause. The supplementary actualCE/KD probe at frozenBAL endpoints finds9/16 negative QA–number bundles in both models, below the60% component. Native continuation has10/16 negative/adverseCE bundles versusFull9/16; color/relation medians stay positive. This is a limited local antagonism signal, not a stable compression-specific conflict across seeds. PCGrad training remains UNTESTED under the bounded closeout, not disproven. Standard replay or task sampling improvements are attributed to prior art; no additional loss or independent function-retention algorithm is claimed without a distinct mechanism and matched evidence.

![Local functional gradient alignment](../research/phase12/figures/development-gradient-alignment.png)

### 6.4 Learning trajectories and historical language diagnostics

On32 separate development articles, nativeR0 and BAL both move from71.875% QA at84 steps to68.750% at680. Reconstruction NLL improves2.16493→1.47486 forR0 and2.15983→1.44569 forBAL, while continuation improves1.62672→1.56154 and1.62909→1.57556. Thus reconstruction learning is visible without a uniform QA improvement; the bounded study does not expand these recipes to1M/4M. The independently scoped spectral-frame nativeB1M endpoint has75% developmentQA; the saved native-process-wall-budget BASS prefixes have71.875%. Changing contention and only32 articles preclude an equal-exclusive-compute claim.

Historical fixed LAMBADA is100/192 for new nativeB96,98/192 for matchedBASS,96/192 for all-rowBASS,105/192 for matchedFull and109/192 for OriginalFull. ReplayR0/BAL both yield105/192. NativeB deltaNLL on the historical64-paragraph,23-source SQuAD diagnostic is+0.019457; nativeR0/BAL are+0.020389/+0.013126. This is neither a new blind book-language test nor general PPL confirmation. These observations and the weak State64 multi-token suite restrict broad replacement claims.

## 7 Discussion and limitations

This study compares small pretrained selectiveSSMs, principally one370M checkpoint family and one available GPU. Scalar-within-head transition algebra does not establish results for coordinate-specific transitions or arbitrary hybrid architectures. Native rank reduction also narrows pre-nonlinearity B/C features, while BASS retains128 original channels; a deficit cannot isolate recurrent storage capacity alone. Selected-row matching and wider-row recovery answer different fairness questions, and equal teacher/input positions do not certify equal student-kernel compute. Two seeds improve robustness evidence but do not characterize all recovery variability.

Candidate ranking can preserve correct and incorrectFull preferences, and substantial answer priors limit its interpretation as memory. Canonical article IDs improve source isolation but do not prove unobserved-pretraining purity. Open generation, autonomous dialogue, longer histories, lower precision, quantized matched recovery and another GPU require their own evidence. New memory-suite controls identify format/task-specific behavior rather than universal information capacity. No effective-rank diagnostic is converted into a full-model minimum-state theorem.

Both confirmation sources use Wikipedia content; article/source independence is not cross-genre generalization. The present draft is not final submission approval. The stronger baselines have been trained and the final source audit passes, and the admitted statistical confirmation plus48 principal execution receipts have been recovered after the endpoint interruption. Their mixed endpoint-specific results replace no historical threshold or failed primary condition. Bounded secondary screens/development curves are documented separately. The main empirical study does not depend on discovering a new replay method.

## 8 Conclusion

Matched recovery and exact-checkpoint accounting are necessary to interpret state compression. Historical native96 evidence supports a scoped quality/resource comparison against rotated states on one stack, while the new stricter article cohort leaves several prespecified noninferiority comparisons inconclusive. Candidate priors, functional regressions and software variability limit broader claims. Stronger-row recovery and the second seed are reported without changing the margin or replacing confirmation data. Ordinary replay is a recovery baseline, and shared-history routing is prior art; neither is presented as a new algorithm. The completed primary confirmation supports an endpoint-limited empirical paper, while universal replacement and a new compression-algorithm claim remain unsupported.

## Appendix A Reproduction and accounting

Use frozen package hashes, source revisions, checkpoint SHA256 values and aggregate receipts in`research/phase12/`. The main model has48 Mamba2 layers, residual width1024 and original state dimension128; heads, expanded width andD are unchanged. Asset/configuration fingerprints pin padding, tied embedding/readout and library versions. Provide independently authorized assets or rebuild the cited public fixtures; hashes are not a substitute for asset access. This repository exports public code, aggregate numbers and provenance receipts, not model weights, adapters, raw prompts or machine logs. The current Phase12 revision is a local delivery for author review; the draft does not imply release or external-submission approval.

The approved frozen-source runner never synchronizes editing code into an active experiment. Training/quality use pilot-based shared-GPU admission, with the reserve deviation disclosed below; formal timing requires a quiet window and never terminates external work. Cumulative GPU-designated process wall, simultaneous wallclock, teacher component time, CPU admission waits and interrupted runs are reported separately. They are not interchangeable with GPU-exclusive hours.

The first auxiliary memory/replay bank confounded labels with fact load. Preserve the completed control and interrupted pilot, count their costs and do not relabel them as confirmation. A separately frozen orthogonal bank and fresh seed12107 replace this known data shortcut before BAL confirmation. The source-overlap repair likewise retains the initial fixture and outputs rather than stitching them into final statistics. Every failed, superseded, unrun and blocked condition appears in the failure/evidence records.

Final designated process wall totals17.9808h, counting simultaneous processes separately; the observed nonformal stage span is8.8117h. This includes failed/superseded execution and excludes CPU-only admission waits; it is not exclusiveGPU busy time. The1,023-sample anonymous observer records minimum free memory1,463MiB, below the nominal3GiB admission reserve in five samples. Admission therefore did not guarantee the target during transients. No completed owned record reportsOOM, but whole-card aggregates cannot establish external-user health or allocation ownership. All64 timing processes separately pass observed single-context windows. The owned observer is stopped and no further experiment is launched.

BF16, Nsight HBM/L2 and authorized cross-GPU replication retain recorded limitations. StandardPCGrad, additional64 answer-position replay, all-rowBASS balanced replay, strict exclusive-compute superiority and formalBAL-checkpoint resources are UNTESTED rather than disproven. No statistics or speed from other endpoints fill these gaps.

## Appendix B Shared-history computation

Tree Training already covers differentiable recurrent parent routing and causal-convolution history. The inherited2048-history/8-future comparison passes unclipped-gradient and optimizer gates: shared updates take2.681s with18.322GiB versus6.594s/8.331GiB for per-layer checkpointing. This is a measured time–memory tradeoff, not uniform dominance or complete online-teacher throughput. The256/16 and1024/16 shared gradients have relativeL2 errors2.58e−5 and4.76e−5 and fail the unchanged2e−5 gate despite allclose. Their timings remain diagnostic. No new shared-training algorithm or separate paper is developed.

## References

See [the bibliography](references.md), [Phase12 novelty audit](../research/phase12/LITERATURE_NOVELTY_AUDIT.md), and the historical Phase11 shared-training audit for primary sources, exact versions and implementation scope.
