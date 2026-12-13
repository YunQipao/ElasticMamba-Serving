# What Survives State Compression? A Matched-Training Study of Native and Rotated Selective State Space Models

**Submission manuscript for author review, Phase 13. The frozen empirical results below are complete. Venue formatting and actual submission require separate author approval.**

## Abstract

Recurrent-state compression can reduce active memory while preserving a language model's residual and expanded computation widths. We conduct a matched-training study of native coordinate states and BASS-style rotated states in pretrained Mamba-2, including a stronger all 128-row rotated recovery control. Five second-seed arms share 1,057,624 supervised positions; selected-row and all-row scopes expose 9.48 M and 12.64 M trainable parameters. On 640 independently sourced articles, State96 candidate-ranking deficits versus rotated models are modest, but several prespecified domain-level −5 pp noninferiority intervals remain inconclusive. Separately evaluated open-answer EM meets that margin against BASS for both seeds and the stronger-row control. A prespecified State64 comparison passes ranking margins against matched BASS and Full, while Wikipedia open EM remains inconclusive. Candidate priors explain much of Wikipedia ranking performance, limiting a pure-memory interpretation. Checkpoint-bound execution is assessed separately: active FP32 cache falls 24.25%/48.49% at ranks 96/64 relative to Full. Forty-eight clean-process comparisons confirm batch 16 Graph reductions of 10.40%/5.79% against stronger BASS96 and 11.74%/9.81% against matched BASS64 for 128/128 and 512/64 requests, with narrower endpoint-specific quality conditions. In separate quality-only checkpoints, ordinary balanced replay improves five of six native complete-answer memory endpoints, but natural QA retention remains uncertain and teacher processing increases 3.516-fold relative to the ordinary target envelope. The study contributes controlled evidence on endpoint-dependent recovery and execution cost, with failures and limitations disclosed; it does not introduce pruning, rotation, KD or replay as new algorithms.

## 1 Introduction

A recurrent language model retains a fixed-dimensional state instead of a growing attention cache. This makes state capacity a practical resource axis, but fewer state coordinates do not automatically produce a better deployed model. A compressed state may preserve candidate-answer preferences while losing natural generation or delayed recall. Restoring a model with question answering may also change memory functions in an uncompressed Full model. Finally, a compact representation can incur input/output transforms that dominate the time saved by smaller recurrent tensors.

We ask three empirical questions. First, how do native and rotated state representations compare after the same recovery supervision, including a stronger rotated adaptation range? Second, which apparent quality differences reflect historical information rather than answer priors, and which losses arise from recovery training itself? Third, do exact quality checkpoints offer measured resource benefits after equivalent execution optimization?

We focus on Mamba-2 (370M) State96 as the main comparison, with State64 as a low-capacity functional boundary and historical 130M experiments as a scale diagnostic. The original state dimension is 128. Residual width, expanded computation width, heads and D skip path remain unchanged. This is fixed-configuration request execution, not mid-request width switching or a serving scheduler.

Our contributions are a matched-training comparison with selected-row and all-row controls; an independently sourced, article-disjoint complete-answer benchmark with open-answer and context controls; and a numerical-gated, exact-checkpoint execution study. We report unsuccessful recipes, capability-floor failures and stronger-baseline limitations. We do not claim that ordinary recovery, coordinate slicing, state rotations or shared-prefix routing are original algorithms.

## 2 Related work

[GHOST](https://proceedings.mlr.press/v306/menezes26a.html) selects physical B/C coordinates with grouped output-aware saliency. [BASS/SPAR](https://arxiv.org/abs/2610.36617v2) uses write/read statistics, balanced subspaces and protected layerwise allocation; SPARE studies state-aware compact execution in hybrid recurrent models. CompreSSM and Minitron-SSM investigate learning/compression and structured pruning. These are direct precedents for the mechanisms compared here. The inherited spectral-coordinate initializer is not labeled as a complete official GHOST reproduction; a separately constructed GHOST2-statistic initializer is also tested. Mechanism adaptation, complete reproduction and newly trained artifacts are identified separately in the evidence ledger.

ElastiLM and MatMamba motivate recovery and nested capacity, but this study does not introduce another head-ranking scheme or claim multi-rank training novelty. [Distill and Replay](https://aclanthology.org/2020.coling-main.318/), Learning without Forgetting and [PCGrad](https://arxiv.org/abs/2001.06782) provide established approaches to preserving old functions or coordinating tasks. We diagnose gradients before invoking conflict as an explanation; replay improvements shared by Full and compressed models are training-recipe effects.

HELMET and SCBench motivate diverse functional endpoints, controlled context conditions and explicit cache lifecycles. Our local base-model QA tasks are derived diagnostics, not official benchmark scores. Tree Training already covers differentiable recurrent parent-state routing and convolution history across branches; inherited shared-history results remain an appendix. References and the Phase13 novelty audit document exact sources and implementation scope. Weight interpolation is already established by [Model Soups](https://proceedings.mlr.press/v162/wortsman22a.html) and [WiSE-FT](https://arxiv.org/abs/2109.01903v3); [LESS](https://proceedings.mlr.press/v235/xia24c.html) provides optimizer-aware influence selection. Auxiliary interpolation, gap-directed sampling and exact teacher caching are practical baselines, not new algorithms.

## 3 Representations and recovery controls

### 3.1 Native and rotated recurrent states

For a fixed local input trajectory, suppressing head/group indices, write the Mamba-2 recurrence as

\[
 S_t=\alpha_t S_{t-1}+u_t b_t^\top,\qquad y_t=S_t c_t+D\odot u_t.
\]

Here u is the SSM input and b includes the head-specific discretized write scaling; the displayed readout precedes the surrounding gate/normalization and output projection. The transition is scalar within a head. A full-rank invertible state change can transform writes and reads consistently; a thin state basis retains only a subspace. This local algebra does not remove nonlinear inter-layer effects or prove that a reduced model preserves language behavior. In particular, a general dense transform cannot commute through causal Conv and SiLU. A physically native low-rank student learns its B/C projection and convolution parameters; it does not absorb an arbitrary post-nonlinearity rotation exactly.

The rotated baseline in this repository is specifically a **BASS-inspired orthogonal balanced-subspace adaptation**, not a complete reproduction of published BASS/SPAR. Its inherited 370 M calibration uses 2,048 source tokens. It forms a write Gramian from post-convolution B weighted by RMS dt across heads, and a read Gramian from post-convolution C. With PSD roots Lc/Lo and SVD(LoᵀLc)=UΣVᵀ, it takes Q=QR(Lc V) and uses the first r orthonormal columns for both writes and reads. The shared orthonormal-prefix construction follows the published BASS mechanism in §5.2; the inherited 2,048-token calibration differs from its 4,096-token setup, and the recovery/runtime code is a local adaptation. We retain the short artifact label BASS for continuity; all 128-row recovery is an upper-scope control for this fixed adaptation, not every possible published rotated baseline. Exact source/hash provenance is recorded in the baseline-mechanism receipt.

The native path directly produces the retained coordinates and needs no online dense state basis. The rotated path retains the original pre-nonlinearity B/C channels, then writes/reads a compact state using the fixed basis and equivalent merged projections where legal. Both preserve the full head, residual and expanded widths. Current kernels tile 112/96/128 similarly; memory reduction alone is not a latency theorem.

### 3.2 Training matching and stronger baselines

The main recovery uses pretrained frozen Full outputs with CE/KD weights .75/.25, temperature 1, AdamW 1e-4 and gradient clipping 1. The frozen B sampler mixes public-book language targets with natural QA, continuation and cue-based reconstruction from the same training source. All new primary arms use 2732 updates and the identical seeded schedule. Final checkpoints are fixed before confirmation; 84/680/1366 snapshots are development curves, not confirmation-selected endpoints.

Selected-row native 96, BASS96 and physical Full128 adapt 9,483,264 parameters. The name Full96 refers to 96 adapted B/C-coordinate rows, not a 96-dimensional Full cache. Stronger BASS96 adapts all 128 original rows while retaining 96 recurrent coordinates; wider Full128 is a separate range control. Parameter matching does not make these function classes identical. All five second-seed arms complete 2732 updates with 1,057,624 supervised positions:1,049,088 language,3,072 QA and 2,732 each continuation/reconstruction. Each processes 1,499,896 actual inputs and 1,835,904 padded teacher positions in 2,732 teacher forwards. All-row BASS and wider Full adapt 12,644,352 parameters. Observed process walls range 25.8–48.8 minutes under changing contention; they are not exclusive GPU-compute comparisons. See the training-cost figure and exact counters.

We record predicted targets, actual input positions, padded teacher positions, teacher forwards, parameter counts, synchronized teacher-section time, process wall and peak. Teacher time is part of process wall, not an additional budget. Co-resident training/quality is admitted with measured memory headroom; wall comparisons under changing contention are not exclusive-GPU-time comparisons. The saved native-wall-budget prefixes are therefore a labeled diagnostic rather than proof of precisely matched GPU compute.

![Second-seed training counters and contention-sensitive process wall](../research/phase12/figures/second-seed-training-cost.png)

## 4 Evaluation and confirmation protocol

### 4.1 Article-level provenance and endpoints

The final confirmation has 320 NQ and 320 original TriviaQA-Wikipedia articles, one fixed question per canonical Wikipedia page ID. Release metadata and archived MediaWiki redirects identify articles. Exclusions include known training/development/evaluation articles, normalized questions and prior full-passage 16-word shingles. Unknown candidate identities are rejected. Canonical-ID hashes keep development disjoint from every blind-length variant; cross-source article IDs and shared observed content are also excluded. This certifies recorded source isolation, not absence of pretraining exposure or every semantic web mirror.

A separate 32-article/domain Full-only development set passes the frozen chance-floor and 50% point-accuracy requirements at 128/256/512. The predeclared longest-passing rule selects 512. Release answer spans and a deterministic desired position choose the visible window; passage boundaries clip placement. Histories include shorter passages and do not have a uniform answer-position distribution. Answers span 1–8 tokens. Candidate token lengths and lexical types are matched within each article; mean complete-answer token log probability is primary, with first-token scores separate. Open greedy EM/F1 uses no candidates, at most 12 tokens and newline/EOS stopping. These are local derived tasks, not official NQ/TriviaQA open evaluation.

A staged source-integrity audit invalidated two preliminary cohorts before final matched-model confirmation. The final exclusion set contains 3,095 canonical articles and conservatively covers all 442/48 SQuAD train/development titles,721 QuAC validation titles and 100 CoQA Wikipedia validation titles, together with five prior question catalogs and observed content. Metadata joins preserve redirects and exact title encodings. An execution-side read-only audit checks 14,571 historical token streams containing 1,731,050 tokens, including the old training/evaluation banks. A prospectively specified literal 16-token rule removes one further candidate; the admitted fixture has zero 16/32-token overlaps in both development and blind splits. This is recorded-source isolation, not complete semantic or pretraining decontamination.

The sole admitted primary artifact is SHA256`9313d0cbd32ba167004599482e58948210308dc74e90fb8a63915fbaf606a68b`. Every 64 development object remains unchanged, preserving the Full-only 512 selection. The entire final 13-checkpoint matrix is restarted under this artifact. All preliminary source-invalid outcomes and process costs remain archived, and no scores are stitched across versions. The original MRQA TriviaQA-web release was changed before model scoring because strict exclusions could not supply the planned audited sample; the new Wikipedia domain cannot directly confirm the historical web-domain result.

Correct, absent, unrelated, literal-counterfactual and constructed reference-answer histories separate complementary behaviors. A reference history is not autonomous dialogue. Canonical candidate casing differs from the first passage mention in 108/320 Wikipedia cases, and only 202/320 complete candidate token sequences occur literally in their histories, versus 320/320 NQ histories. All candidates have matched complete token lengths and distinct first tokens; the inherited first-token diagnostic remains less complete than the primary full-answer score. Fixed surface effects and candidate priors limit a pure-memory interpretation. No post-outcome reformatting rescues the confirmation.

### 4.2 Statistics and claim hierarchy

Primary ranking reserves alpha=.05/12 for two seeds, three references and two domains, using 100,000 paired article bootstrap resamples and a −5 pp noninferiority margin. Missing historical all-row controls remain UNTESTED. We report per-source, macro and weakest-source effects, original-correct retention and new errors; seeds share articles and are not additional independent documents. Open-answer/control intervals are separately labeled. Phase12 open EM uses a separately reported secondary family on the same articles, with per-contrast alpha=.05/12; it is not an independent cohort or a joint 95% guarantee across ranking, EM and F1. Historical Phase11 ranking uses alpha=.05/4, while its open EM/F1 intervals are descriptive 95% bounds. The audit does not add a new F1 acceptance gate. Historical variance suggests that 320/domain may not establish a 5 pp open-EM margin; rank noninferiority cannot supply that claim.

A new 384-family complete-answer recall suite balances all four labels within 4/8-fact loads and tests random records, two-word colors/relations and four-digit numbers, each at paired near/far distances. The 128 independent families/task are the inferential units. These memory accuracies rank four complete candidate answers by mean token log probability; they are not unconstrained recall EM. Training, development and confirmation use distinct keys and surface forms. No-history and matched-load unrelated-history conditions measure agreement with the original answer. Full ability must exceed chance under simultaneous correction before a pretrained-function preservation claim. Additional question-agnostic first/last-fact and majority-answer controls expose task priors; exceeding 25% alone does not demonstrate correct queried-record retrieval. These controls do not replace the frozen quality gates. Near/far relocate filler as well as query delay and are not a pure causal forgetting intervention.

We distinguish mechanism correctness, bounded research value, independent algorithm/resource advantage and paper/deployment readiness. General replacement still requires language ΔNLL upper≤.1, every capable principal memory difference lower≥−5 pp, and original numerical gates. A scoped ranking/resource result need not satisfy general replacement, but must disclose its narrower domain.

## 5 Independent quality and resource results

### 5.1 Matched quality and stronger rotated recovery

The frozen independent article confirmation does not reproduce every planned domain-level noninferiority result. Deficits are small in point estimate, but several simultaneous intervals cross the −5 pp margin. Table 1 reports the main second-seed endpoints; the first seed uses the same articles and is not additional sample size.

| Model / recovery scope | NQ rank % | Wiki rank % | NQ EM % | Wiki EM % | NQ F1 % | Wiki F1 % |
|---|---:|---:|---:|---:|---:|---:|
|Original Full|67.188|76.875|10.312|20.625|21.340|33.939|
|Native96, seed1|71.875|75.312|19.688|31.875|30.956|44.060|
|BASS96, seed1|72.500|77.188|18.750|28.125|30.103|41.529|
|Native96, seed2|69.688|76.562|18.125|31.875|30.445|44.063|
|BASS96 /96 rows, seed2|70.938|76.250|16.562|27.812|29.395|41.716|
|BASS96 /128 rows, seed2|71.562|76.875|15.937|27.500|28.274|42.733|
|Full128 /96 rows, seed2|70.938|77.500|20.312|30.312|33.549|44.221|
|Full128 /128 rows, seed2|71.250|78.438|20.000|29.688|32.701|43.041|

For seed 1, native−BASS ranking is−0.625 pp [−4.375,+3.125] on NQ and−1.875 pp [−5.625,+1.562] on Wikipedia. For seed 2, these effects are−1.250 pp [−5.938,+3.438] and+0.312 pp [−3.438,+4.062]. Against all 128-row BASS, seed 2 differences are−1.875 pp [−6.250,+2.188] and−0.312 pp [−4.062,+3.438]. Thus neither seed establishes the planned two-domain native/BASS statement on this new cohort, and the stronger-row comparison remains inconclusive. These intervals do not establish inferiority beyond 5 pp either. The first seed versus matched Full passes both domain margins; the second does not on NQ. Macros and secondary endpoints cannot replace the prespecified domain requirement. The older Phase 11 success remains a valid historical result under its own cohort/provenance limitations, not a substitute for this confirmation.

The original Full reference ranks 67.188%/76.875% with the correct article, versus 49.062%/75.000% without it. New Native96 ranks 69.688%/76.562% with the article versus 50.625%/75.625% without. Wikipedia candidate/question priors therefore explain most absolute ranking performance; NQ exhibits a much larger descriptive context effect. Only 15.56%/16.09% of eligible Original Full cases answer both the true and literal-counterfactual histories correctly, versus 23.49%/20.19% for new Native. Such edits are a local responsiveness control, not proof of semantic counterfactual understanding. Reference-answer histories, answer-length strata, original-correct retention and new errors are retained in the aggregate record.

On its separately intervalled secondary endpoint, native open EM satisfies the −5 pp margin versus BASS in both domains for both seeds, and versus the second-seed all 128-row control. The all-row differences are+2.188 pp[−1.875,+6.562] on NQ and+4.375 pp[−0.312,+9.062] on Wikipedia. The corresponding macro difference is+3.281 pp[+0.156,+6.562], a secondary signal on the same articles rather than a new primary hypothesis. Native versus matched Full NQ open EM remains inconclusive. This endpoint-specific success does not turn the joint primary ranking confirmation into a pass.

Open generation is measured as a separate endpoint on the same 320 articles/domain; it is not statistically independent of candidate ranking. Its percentages above must not be presented as official open QA or borrowed rank noninferiority. Candidate casing/whitespace and short base-model generations impose additional limitations. No test sample, checkpoint or margin is changed after receiving these outcomes.

![Primary ranking and separately reported secondary EM boundaries](figures/claim-boundaries.png)

Full96-fit in the figure denotes a physical Full128 model with 96 adapted B/C rows. The two endpoint families reuse the same articles; the second panel cannot substitute for the first.

### 5.2 Checkpoint-bound execution

Every timing artifact binds its exact adapter/checkpoint SHA, quality output and fixture. Timed request streams are identical seeded teacher-forced tokens at fixed Prefill/Decode lengths, rather than complete free-generation QA latency. Adapter tensors are merged; weights, basis buffers and runtime caches are counted separately. Weights and persistent Conv/SSM states are FP32. All compared Native/Packed backends inherit the same FP64 transition-prefix accumulation repair; this is not an unmodified-stock-kernel claim. Correctness requires both FP32 allclose(atol.002,rtol.0002) and relative L2≤2e−5 on logits and all Conv/SSM states, Prefill/Decode and Graph/Eager, plus eight-document answer-probability checks. Top 1 agreement is insufficient. BF16 and Nsight counters retain their historical blocked status.

Phase 11's 90 accepted independent processes are reused rather than rerun or pooled. For the historical seed at batch 16, Graph request reductions against matched BASS are 12.03% for 128/128 and 7.09% for 512/64, positive in all three rounds. Native96 active cache is 24.25% smaller than FP32 Full and essentially equal to same-rank BASS. The same-A100 older-stack reduction is 4.912%, below the frozen 5% practical gate, so software-independent practical acceleration is not established. Native conversion can have a larger lifetime peak despite a smaller timed peak.

The new principal grid completes 48 fresh processes: eight roles, two request shapes and three interleaved rounds, with all 16 conditions accepted. Each binds the exact quality/checkpoint and asset hashes, explicit real-document probabilities, Prefill/Decode and all Conv/SSM/Graph metrics; observed context count never exceeds one. No prior 90-process observation is pooled into these new ratios.

| Native model / reference | Graph reduction 128/128 % [range] | Graph reduction 512/64 % [range] |
|---|---|---|
|Native96 / all 128-row BASS96|10.398 [7.389,13.567]|5.786 [5.626,8.158]|
|Native96 / faster valid Full|2.457 [2.345,6.195]|3.912 [0.657,5.701]|
|Native64 / matched BASS64|11.739 [10.569,12.122]|9.807 [6.384,11.794]|
|Native64 / faster valid Full|11.649 [10.587,13.087]|11.091 [10.747,14.084]|

Reductions are medians of the three round-paired ratios, not ratios of displayed latency medians. Native96 and 64 pass the frozen>=5%/positive-all-rounds criterion versus their BASS references. Native96's 2.457/3.912% versus faster Full does not reach 5%; Native64's 11.649/11.091% does. Quality scope differs: Native96 satisfies the separate open EM constraint against BASS while primary ranking is incompletely confirmed; Native64 satisfies its secondary ranking constraint against BASS/Full while some open EM constraints fail. No statement of universal or joint quality equivalence follows.

| Deployed role | Active Conv+SSM bytes/slot | Unique weight+buffer MiB | Basis MiB, included |
|---|---:|---:|---:|
|Packed Full128|52,101,120|1405.986|0.000|
|Native96|39,469,056|1393.904|0.000|
|All-row BASS96|39,518,208|1408.236|2.250|
|Native64|26,836,992|1381.822|0.000|
|BASS64|26,935,296|1407.486|1.500|

Runtime adapters are merged and retain zero separate adapter storage. Native96/64 active cache is 24.245%/48.491% smaller than FP32 Full, but only 0.124%/0.365% smaller than the same-rank rotated counterpart; rotation-removal latency, not large extra same-rank cache capacity, distinguishes native execution here. All TTFT/TPOT, Eager/Graph, throughput, reserved/allocated peaks and source binding appear in the resource report. Timed streams are standardized teacher-forced model requests, not end-to-end four-candidate or free-generation QA services.

Cold costs materially qualify the result. The first principal Native96 process records 25.34 s to model-ready and 295.68 s for its first Eager request before validation, versus 12.66 s for the first all-row BASS96 request. Persistent compiler caches are shared and the cause is not isolated, so these are harness observations rather than minimal independent deployment-load estimates. They are retained instead of discarding cold outliers. Native lifecycle peaks can exceed BASS/Full even though its timed cache bytes are smaller; allocated, reserved and driver-sampled peaks are distinct. No blanket cold/lifecycle or system-memory advantage is claimed.

![Quality, active capacity and resident request cost](figures/quality-capacity-latency.png)

Quality labels are descriptive macro percentages; domain-level intervals determine acceptance. Error bars show three-process observed ranges, not confidence intervals. The panels use different recovery recipes and endpoint conditions, so they are distinct scoped working points rather than a universal capacity Pareto frontier. The full two-shape measurements remain in the frozen resource tables.


Latencies use the inherited synchronized host perf_counter intervals around model Prefill/Decode, including launch overhead; these are not isolated CUDA-event kernel times. Formal processes use quiet observed single-context windows and interleave layouts across three rounds. Report observed process ranges separately from statistical confidence intervals. The peak counter through the first request also includes model construction. First-process-request instrumentation precedes numerical validation and includes resident conversion/validation parents with shared persistent compiler caches; it is not minimum standalone cold deployment. Module-to-model-ready, first actual request, after-validation timing, lifetime peak and timed peak are separate quantities. The one-GPU study cannot establish hardware universality. Quantized Full uses a different precision/training comparison, and paused INT8 payload compression is not active recurrent-state quantization.

## 6 Training forgetting and functional recovery

### 6.1 Training-induced regression

Historical 130 M Full adaptation reduces near-color recall from 74.48% to 27.08%. In the exact historical 370 M primary checkpoints, native 96 and adapted Full both show a−16.15 pp near-color gap against original Full on the old bank. Compression is therefore not the sole origin of functional regression. Different tasks recover unequally, and some historical Full endpoints fail the chance-floor requirement; those cannot support reliable preservation claims.

The earlier answer-position R05 supplement raises native 96 near-color recall from 69.27% to 98.44%, but far numbers and some natural QA remain deficient. Its padded teacher cost is approximately 7.7 times the relevant union-envelope ordinary B reference, so equal supervised-target counts do not imply equal compute. Those checkpoints are distinct from the main 1 M quality/resource artifacts.

### 6.2 Balanced replay and the State64 boundary

The replay checkpoints are separate from the B-seed 12101/rank 96 and P10-seed 11101/rank 64 artifacts used in formal resource measurements. No formal latency or same-quality Pareto benefit is assigned to BAL merely because it has the same physical rank. The bounded new comparison uses ordinary balanced answer replay and a length/target-envelope-matched language replacement control, across native 96/BASS96/Full. The frozen endpoint is 680 updates and 263,243 targets per arm, with no automatic 1 M expansion. All six corrected arms finish the fixed endpoint. Native96 R0→BAL changes near/far colors from 42.19/41.41% to 58.59/62.50%, numbers 53.91/50.00% to 65.63/71.88%, and relations 43.75/44.53% to 51.56/60.94%. Under the eighteen-contrast family, five native intervals exclude zero; near relations remain uncertain. Full improves by 7.81–17.97 pp across point estimates and BASS by 4.69–15.63 pp. These improvements across representations support ordinary replay as a functional-training solution, rather than a new state-specific loss. At native BAL, correct-history advantage over unrelated histories is 25.78–48.44 pp with all separately corrected lower bounds positive. On the fixed 64-article/domain supplement, native BAL−R0 ranking changes are 0.000 pp[−6.250,+6.250] on NQ and−1.562 pp[−9.375,+4.688] on Wikipedia (six-contrast correction). The−5 pp retention condition is not confirmed despite small point changes. Open EM changes are 0/+1.562 pp; zero empirical-bootstrap width where all 64 differences vanish cannot establish population identity. Replay processes 1,606,658 padded teacher positions in 2,720 forwards per arm,3.516 times the teacher positions and 4 times the calls of the ordinary 680-step B envelope. These costs and uncertainty prevent a free, universal repair claim. Development trends are evaluated separately and do not select endpoints. Conditional preservation and new learning also differ: native far-number retention of Original Full-correct cases rises 53/59→59/59 while newly correct cases rise 11→33; near-relation retention falls 43/50→42/50 despite higher total accuracy. These counts use the same paired families, not additional samples. Question-agnostic majority answers already yield 41.80%,47.66% and 49.41% for colors,numbers and relations, respectively; merely exceeding 25% is insufficient evidence of queried-record retrieval.

The fixed P10-native 64/BASS64 comparison passes the prespecified secondary candidate-ranking margin in both sources: native 71.562/76.562% versus BASS 69.375/77.500%, paired differences+2.188 pp[−2.812,+7.500] and−0.938 pp[−4.688,+2.812]. Native versus matched Full ranking also passes both margins. Open EM 17.500/27.812% versus BASS 15.312/30.625% leaves Wikipedia noninferiority unconfirmed:−2.812 pp[−6.875,+1.250]. Thus 64 can support a narrower ranking endpoint if exact-checkpoint resources pass, not general open-answer equivalence. The correction and P10 recipe/initializer/seed differ from primary 96; acceptance differences do not imply that 64 intrinsically outperforms 96.

On new complete-answer tasks, Native64 P10 near/far colors are 42.97/42.97%, numbers 52.34/46.09% and relations 36.72/42.97%. Original Full is also weak, and majority-answer priors are competitive. This suite changes values, answer tokenization, random queried records and surface form relative to historical 88.54/82.81% single-token color scores; it does not isolate a capacity effect. Historical LAMBADA 99/192 versus Original Full 109/192 remains a separate functional gap. No new 64 replay trajectory is trained. Exact-checkpoint execution results are reported separately.


### 6.3 Local gradient and update diagnostics

We do not infer gradient conflict merely from accuracy tradeoffs. The development probe measures B/C and Conv gradient cosines/norms and actual losses after one fixed QA update, restoring parameters between independent bundles. The initial reconstruction prompt was semantically invalid and is excluded; its correction is separately evaluated. The corrected two-seed CE-only probe uses the same 16 independent development bundles in native 96 and matched Full. Median QA–color/number/relation gradient cosines are mostly positive; continuation is weakly negative, with native medians−0.0109/−0.0142 across the two seeds. Corresponding one-step true CE changes are recorded rather than inferred from cosine alone. This local CE probe does not establish conflict under the full recovery objective or a compression-specific cause. The supplementary actual CE/KD probe at frozen BAL endpoints finds 9/16 negative QA–number bundles in both models, below the 60% component. Native continuation has 10/16 negative/adverse CE bundles versus Full 9/16; color/relation medians stay positive. This is a limited local antagonism signal, not a stable compression-specific conflict across seeds. PCGrad training remains UNTESTED under the bounded closeout, not disproven. Standard replay or task sampling improvements are attributed to prior art; no additional loss or independent function-retention algorithm is claimed without a distinct mechanism and matched evidence.

![Local functional gradient alignment](../research/phase12/figures/development-gradient-alignment.png)

### 6.4 Learning trajectories and historical language diagnostics

On 32 separate development articles, native R0 and BAL both move from 71.875% QA at 84 steps to 68.750% at 680. Reconstruction NLL improves 2.16493→1.47486 for R0 and 2.15983→1.44569 for BAL, while continuation improves 1.62672→1.56154 and 1.62909→1.57556. Thus reconstruction learning is visible without a uniform QA improvement; the bounded study does not expand these recipes to 1 M/4 M. The independently scoped spectral-frame native B 1 M endpoint has 75% development QA; the saved native-process-wall-budget BASS prefixes have 71.875%. Changing contention and only 32 articles preclude an equal-exclusive-compute claim.

Historical fixed LAMBADA is 100/192 for new native B 96,98/192 for matched BASS,96/192 for all-row BASS,105/192 for matched Full and 109/192 for Original Full. Replay R0/BAL both yield 105/192. Native B delta NLL on the historical 64-paragraph,23-source SQuAD diagnostic is+0.019457; native R0/BAL are+0.020389/+0.013126. This is neither a new blind book-language test nor general PPL confirmation. These observations and the weak State64 multi-token suite restrict broad replacement claims.

![Function recovery and teacher-position cost](figures/function-recovery-cost.png)

The same six complete-answer functions improve unevenly in native, rotated and Full models. Teacher positions quantify a different cost from exclusive training time; changes in old function and QA quality require their own comparisons.

### 6.5 State64 complete-answer quality panel

These are the same frozen P10 checkpoints as the State64 execution comparison, not the96 B-recipe models. Intervals and retained/new-error counts remain in the endpoint ledger.

| P10 model | NQ rank % | Wiki rank % | NQ EM % | Wiki EM % | NQ F1 % | Wiki F1 % |
|---|---:|---:|---:|---:|---:|---:|
|Native64|71.562|76.562|17.500|27.812|29.069|42.115|
|BASS64|69.375|77.500|15.313|30.625|28.473|43.620|
|Full128 /64-row fit|70.625|76.875|18.750|31.250|32.215|44.576|

## 7 Discussion and limitations

This study compares small pretrained selective SSMs, principally one 370 M checkpoint family and one available GPU. Scalar-within-head transition algebra does not establish results for coordinate-specific transitions or arbitrary hybrid architectures. Native rank reduction also narrows pre-nonlinearity B/C features, while BASS retains 128 original channels; a deficit cannot isolate recurrent storage capacity alone. Selected-row matching and wider-row recovery answer different fairness questions, and equal teacher/input positions do not certify equal student-kernel compute. Two seeds improve robustness evidence but do not characterize all recovery variability.

Candidate ranking can preserve correct and incorrect Full preferences, and substantial answer priors limit its interpretation as memory. Canonical article IDs improve source isolation but do not prove unobserved-pretraining purity. Open generation, autonomous dialogue, longer histories, lower precision, quantized matched recovery and another GPU require their own evidence. New memory-suite controls identify format/task-specific behavior rather than universal information capacity. No effective-rank diagnostic is converted into a full-model minimum-state theorem.

Both confirmation sources use Wikipedia content; article/source independence is not cross-genre generalization. The present draft is not final submission approval. The stronger baselines are trained, the final source audit passes, and the admitted statistical confirmation and 48 principal execution receipts are complete. Their mixed endpoint-specific results replace no historical threshold or failed primary condition. Bounded secondary screens/development curves are documented separately. The main empirical study does not depend on discovering a new replay method.

## 8 Conclusion

Matched recovery and exact-checkpoint accounting are necessary to interpret state compression. Historical native 96 evidence supports a scoped quality/resource comparison against rotated states on one stack, while the new stricter article cohort leaves several prespecified noninferiority comparisons inconclusive. Candidate priors, functional regressions and software variability limit broader claims. Stronger-row recovery and the second seed are reported without changing the margin or replacing confirmation data. Ordinary replay is a recovery baseline, and shared-history routing is prior art; neither is presented as a new algorithm. The completed primary confirmation supports an endpoint-limited empirical paper, while universal replacement and a new compression-algorithm claim remain unsupported.

## Appendix A Reproduction and accounting

Use frozen package hashes, source revisions, checkpoint SHA256 values and aggregate receipts in `research/phase12/` and `research/phase13/`. The main model has 48 Mamba-2 layers, residual width 1024 and original state dimension 128; heads, expanded width and D are unchanged. Asset/configuration fingerprints pin padding, tied embedding/readout and library versions. Provide independently authorized assets or rebuild the cited public fixtures; hashes are not a substitute for asset access. This repository exports public code, aggregate numbers and provenance receipts, not model weights, adapters, raw prompts or machine logs. The current Phase13 revision is a local submission manuscript for author review; the draft does not imply release or external-submission approval.

The approved frozen-source runner never synchronizes editing code into an active experiment. Training/quality use pilot-based shared-GPU admission, with the reserve deviation disclosed below; formal timing requires a quiet window and never terminates external work. Cumulative GPU-designated process wall, simultaneous wallclock, teacher component time, CPU admission waits and interrupted runs are reported separately. They are not interchangeable with GPU-exclusive hours.

The first auxiliary memory/replay bank confounded labels with fact load. Preserve the completed control and interrupted pilot, count their costs and do not relabel them as confirmation. A separately frozen orthogonal bank and fresh seed 12107 replace this known data shortcut before BAL confirmation. The source-overlap repair likewise retains the initial fixture and outputs rather than stitching them into final statistics. Every failed, superseded, unrun and blocked condition appears in the failure/evidence records.

Phase12 designated process wall totals 17.9808 h, counting simultaneous processes separately; the observed nonformal stage span is 8.8117 h. This includes failed/superseded execution and excludes CPU-only admission waits; it is not exclusive GPU busy time. The 1,023-sample anonymous observer records minimum free memory 1,463 MiB, below the nominal 3 GiB admission reserve in five samples. Admission therefore did not guarantee the target during transients. No completed owned record reports OOM, but whole-card aggregates cannot establish external-user health or allocation ownership. All 64 timing processes separately pass observed single-context windows. The Phase12 owned observer is stopped; no additional Phase12 experiment is launched.

BF16, Nsight HBM/L2 and authorized cross-GPU replication retain recorded limitations. Standard PCGrad, additional 64 answer-position replay, all-row BASS balanced replay, strict exclusive-compute superiority and formal BAL-checkpoint resources are UNTESTED rather than disproven. No statistics or speed from other endpoints fill these gaps.

## Appendix B Shared-history computation

Tree Training already covers differentiable recurrent parent routing and causal-convolution history. The inherited 2048-history/8-future comparison passes unclipped-gradient and optimizer gates: shared updates take 2.681 s with 18.322 GiB versus 6.594 s/8.331 GiB for per-layer checkpointing. This is a measured time–memory tradeoff, not uniform dominance or complete online-teacher throughput. The 256/16 and 1024/16 shared gradients have relative L2 errors 2.58 e−5 and 4.76 e−5 and fail the unchanged 2e−5 gate despite allclose. Their timings remain diagnostic. No new shared-training algorithm or separate paper is developed.

## Appendix C Query lifecycle and function boundaries

Historical synthetic tests query the first record with a single-token answer. Their `sequential_gold` condition inserts a supplied answer about another fact; this can eliminate a candidate and is not an autonomous conversation or a controlled additional-query-only intervention. Far-color accuracy illustrates the distinction:

| Frozen model | Independent request % | Supplied-answer history % |
|---|---:|---:|
|Original Full128|70.312|40.104|
|B Native96, seed10101|69.792|35.938|
|B BASS96, seed10101|70.312|31.771|
|B Full128 /96-row fit|77.604|43.229|
|P10 Native64|82.812|34.375|
|P10 BASS64|71.354|51.042|
|P10 Full128 /64-row fit|78.646|46.354|

These are inherited paired-family point estimates with their original intervals retained in `research/phase13/records/historical-query-lifecycle.json`, not a new significance test. The96 B and64 P10 recipes differ. Original Full far-number accuracy is25%, limiting a pretrained-capability interpretation of that endpoint. The Phase12 article `reference_history` condition is a different constructed natural-context lifecycle; no autonomous multi-turn-equivalence claim is made. Rank, open EM/F1, continuation, exact recall and these history conditions remain distinct in the final evidence tables.

## Appendix D Endpoint and artifact traceability

The Phase13 audit enumerates 54 frozen Phase11/12 domain-level rank, EM and F1 contrasts in`research/phase13/records/frozen-endpoint-ledger.csv`, with full left/right checkpoint SHA256, original estimate/bounds, interval alpha and unchanged margin. It verifies the 13 quality-checkpoint bindings,64 new resource receipts, common five-arm schedule/counters and the Phase12 receipt hash chain. The audit reuses frozen numbers rather than extending samples or rerunning an advantageous subset. Six of ten available Phase12 primary rank contrasts meet the bound; four are inconclusive, and none supports a loss beyond 5 pp at its frozen interval.

Historical Phase11 NQ uses its recorded document-cluster protocol, later found to contain 315 canonical articles among 320 questions with ten known historical article overlaps. Its sensitivity analysis is retained as historical evidence and does not replace the newer fully article-separated cohort. Differences in cohort, source release and multiplicity prevent treating the two phases as a single pooled trial.

The statistical and resource claim ledgers distinguish dataset isolation, mathematical/physical correctness, bounded research value, specific quality/resource advantages and broad deployment readiness. Ordinary recovery can improve compressed and Full models simultaneously; this alone is not a compression-specific mechanism. The author-facing reproduction checklist specifies independently authorized assets, immutable source packages and the exact limits of release.

## Appendix E Bounded interpolation and lower-cost replay

These Phase13 supplementary experiments do not replace the main Phase12 cohort or repair its failed-to-confirm primary contrasts. A prospectively admitted bank contains 32 development and 128 new blind articles per source, plus 96 development and 768 blind fact families. Canonical IDs and literal 16-token filters exclude the recorded Phase12 histories before model scoring. Both natural sources remain Wikipedia. The synthetic tasks balance four answer labels, 4/8 facts and random queried records, with distinct train/development/confirmation surface forms and keys. They rank four complete candidate answers by mean token log probability, rather than free-generation recall. No new synthetic no-history/unrelated-history causal controls are collected.

### E.1 Compatible interpolation fails to resolve the tradeoff

Corrected Phase12 GHOST2-frame native96 R0/BAL endpoints share initialization, seed 12107, rank, coordinate order and adaptation scope. Only their compatible B/C+Conv/bias parameters are interpolated. Five alphas are screened on development; the preregistered eligible-interior rule freezes alpha=.75 before any blind outcome. Pure BAL already has the best development memory. The final mixture merges into one model, releases validation parents, has zero runtime adapter/basis bytes and passes all Prefill/Decode/logit/Conv/SSM FP32 gates. Its reference three-position convolution history is not the four-slot formally timed SSU cache; no new inference speed is assigned.

| Supplementary endpoint | NQ rank % | Wiki rank % | Six-function mean % |
|---|---:|---:|---:|
|a000|78.906|78.906|43.945|
|a075|75.781|78.906|53.320|
|a100|75.781|78.125|60.938|

Under the frozen sixteen-contrast family, alpha.75 minus R0 changes NQ ranking by -3.125 pp [-8.594,0.000], leaving the -5 pp retention condition inconclusive, while five of six memory intervals are positive. Against pure BAL, all six memory points decline and five intervals exclude zero; far relations change -11.328 pp [-18.359,-5.078]. No other alpha is selected on the blind bank. This is a negative result for the tested joint-function remedy, not a theorem against all weight interpolation. Open EM/F1 and continuation are retained separately in the supplementary aggregate.

### E.2 Matched random and gap-directed replay

Six fixed 680-update arms compare task-balanced random fact sampling with development-only deficit weights [.315,.3425,.3425] in Native96, BASS96 and physical Full128 with 96 adapted rows. All adapt 9,483,264 parameters and receive 263,243 targets, including 248,370 common language and 12,750 memory positions, with identical teacher/objective/optimizer and within-policy schedules. Domain allocations and real context lengths are priced separately. Exact FP32 full-vocabulary teacher log probabilities are cached only for supervised memory targets. Natural teacher inference stays live. No test answer is exposed at deployment.

| Arm | NQ rank % | Wiki rank % | Six-function mean % | Cold-equivalent teacher positions |
|---|---:|---:|---:|---:|
|RANDOM-native96|76.562|79.688|58.854|463,357|
|DEFICIT-native96|76.562|78.906|58.398|462,972|
|RANDOM-bass96|76.562|79.688|53.711|463,357|
|DEFICIT-bass96|76.562|79.688|53.581|462,972|
|RANDOM-full96|77.344|78.906|56.185|463,357|
|DEFICIT-full96|78.125|78.906|55.469|462,972|

Deficit-minus-random task-mean differences are -0.456/-0.130/-0.716 pp in native/BASS/Full; none reaches the frozen +2 pp signal. Per-task and domain intervals use the twenty-four-contrast family, while open EM/F1 and continuation have separately stated secondary corrections. These descriptive between-layout points do not establish an unplanned superiority claim. Additional all-row BASS replay is UNTESTED.

Cold-equivalent teacher positions including a fresh numerical gate are 462,972-463,357 per arm, versus 456,960 for ordinary B and 1,606,658 for the older large-pool replay. Actual shared-cache construction remains paid. The new 96-family pool and seed 13107 differ from the old 768-family pool/seed 12107. On the common new bank, random native replay versus old BAL has far-relation difference -9.766 pp [-17.578,-2.344] and NQ rank difference +0.781 pp [-6.250,+7.812]. Thus cheaper processing is not confirmed equal-quality repair. A remaining gap does not establish compression-specific gradient conflict, and no new PCGrad/conflict matrix or 1 M/4 M expansion is triggered.

### E.3 Cache correctness and measured training cost

Every one of 385 private cache entries passes payload/namespace and freshly batched teacher checks (maximum relative L2 2.06459e-6); a perturbed-value negative control is rejected. The read-only audit costs 61,198 teacher positions and 49 forwards. Per-arm validation also performs one fresh 528-position teacher call and two extra student forward/backward passes, explicitly charged. No cached tensors, checkpoints or raw examples are exported.

A finite 84-update cost ablation uses the same initialization, schedule, targets and objective in three quiet processes: fresh teacher, cold exact cache and warm exact cache. Reported model-build/training walls are 135.710/135.410/117.269 s; supervisor spans rounded by its five-second polling are 139/139/124 s. Cold-cache report wall improves only 0.221%, whereas warm improves 13.589%. Cold construction can absorb short-run savings. This single-process-per-case, ordered ablation with shared persistent compiler effects is not a full-budget speed theorem or an inference-performance claim. All three windows have at most one observed compute context.

Cold/warm checkpoints are identical; their adapted parameters differ from fresh within the original numerical gates (global relative L2 1.03782e-7, maxabs 1.25449e-6), without bitwise identity to fresh. All-cache and trajectory tests verify implementation, not unmeasured task equivalence.

![Resource-only exact-teacher-cache ablation](figures/efficient-replay-ablation.png)

Phase13 completes 23 designated GPU processes in 4.1125 cumulative process hours, with a 2 h 30 m 34 s execution span. These are not exclusive GPU busy hours. The 2,911 anonymous free-memory samples have a minimum of 24,440 MiB and no sample below the 3 GiB target; overlapping samples do not establish external-user health. Origin checks verify all 33 numeric exports, six submitted package hashes and 25 checkpoint-binding references, with no process remaining in the owned frozen trees. These bounded standard-method results remain an appendix to one empirical paper, not a second algorithm paper.

## References

See [the bibliography](references.md), [Phase 12 novelty audit](../research/phase12/LITERATURE_NOVELTY_AUDIT.md), and the historical Phase 11 shared-training audit for primary sources, exact versions and implementation scope.
