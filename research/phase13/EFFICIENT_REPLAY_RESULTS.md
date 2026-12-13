# Efficient replay: quality and fully charged cost

The bounded comparison uses ordinary CE/KD and exact teacher caching, not a new compression algorithm. All six fixed680-update training arms and their blind evaluations complete, followed by the full-cache audit and three resource-only probes. This report derives from the final frozen numerical exports. No confirmation outcome changes allocation, endpoint or sample size.

## Fixed comparison and independent evaluation

RANDOM uses an even task cycle with random within-task fact sampling; deficit weights[.315,.3425,.3425] use the same96-family training pool, initialization, seed13107, B/C+Conv/bias scope and total263,243 prediction targets. The latter are248,370 common language,763 QA,680 continuation,680 reconstruction and12,750 memory-answer positions. Deficit allocation changes which memory tasks receive those positions; it does not change total supervision. The physical Full remains128 even though its selected adaptation range is96. All selected-row controls adapt9,483,264 parameters. No new all128-row balanced-BASS replay arm is trained.

Confirmation reuses the prospectively frozen Phase13 supplementary bank:128 new articles/source and768 independent fact families (256/task, paired near/far), excluding the historical Phase12 article/token bank. Six synthetic functional accuracies rank four complete answers by mean token log probability, not open recall. Natural QA open EM/F1 is separate. Synthetic no-history/unrelated-history causal controls are not newly collected; limited labels and task priors constrain memory interpretation. The final main-paper cohort is not changed.

| Frozen arm | NQ rank % | Wiki rank % | Six-function mean % | Weakest function % | Cold-equivalent teacher positions, including gate | Training-report wall min |
|---|---:|---:|---:|---:|---:|---:|
|DEFICIT-bass96|76.562|79.688|53.581|48.828|462,972|20.158|
|DEFICIT-full96|78.125|78.906|55.469|51.172|462,972|19.733|
|DEFICIT-native96|76.562|78.906|58.398|54.297|462,972|24.427|
|RANDOM-bass96|76.562|79.688|53.711|49.609|463,357|19.947|
|RANDOM-full96|77.344|78.906|56.185|53.906|463,357|21.269|
|RANDOM-native96|76.562|79.688|58.854|54.688|463,357|25.127|

Means above are descriptive task means, not pooled independent samples; the weakest column is the minimum endpoint point estimate. Two distances and multiple models never multiply the independent-family count. Walls are contention-sensitive, not formal exclusive-GPU speed evidence. Full checkpoint hashes, source numeric hashes and all endpoint/control points appear in the supplementary-confirmation/accounting records.

## Prespecified deficit-minus-random contrasts

Each main contrast usesalpha=.05/24 and100,000 paired article/family bootstrap resamples; secondary openEM/F1 uses.05/12 and continuationNLL.05/6. A practical signal requires at least+2pp macro functional improvement, with joint-retention uncertainty separately reported. Zero empirical widths where samples agree do not prove population identity.

| Layout / endpoint | Difference pp [paired interval] |
|---|---:|
|DEFICIT-native96__minus__RANDOM-native96: naturalquestions|0.000 [0.000,0.000]|
|DEFICIT-native96__minus__RANDOM-native96: triviaqa|-0.781 [-3.906,0.000]|
|DEFICIT-native96__minus__RANDOM-native96: color:near|-0.391 [-3.125,2.344]|
|DEFICIT-native96__minus__RANDOM-native96: color:far|-0.391 [-3.125,2.344]|
|DEFICIT-native96__minus__RANDOM-native96: number:near|0.000 [-3.125,3.125]|
|DEFICIT-native96__minus__RANDOM-native96: number:far|-0.781 [-4.297,2.734]|
|DEFICIT-native96__minus__RANDOM-native96: relation:near|-0.781 [-3.906,1.953]|
|DEFICIT-native96__minus__RANDOM-native96: relation:far|-0.391 [-2.734,1.562]|
|DEFICIT-bass96__minus__RANDOM-bass96: naturalquestions|0.000 [0.000,0.000]|
|DEFICIT-bass96__minus__RANDOM-bass96: triviaqa|0.000 [0.000,0.000]|
|DEFICIT-bass96__minus__RANDOM-bass96: color:near|-0.781 [-3.516,1.562]|
|DEFICIT-bass96__minus__RANDOM-bass96: color:far|1.953 [-0.781,5.469]|
|DEFICIT-bass96__minus__RANDOM-bass96: number:near|0.000 [-3.125,3.125]|
|DEFICIT-bass96__minus__RANDOM-bass96: number:far|-0.781 [-2.734,0.000]|
|DEFICIT-bass96__minus__RANDOM-bass96: relation:near|0.391 [-3.906,4.688]|
|DEFICIT-bass96__minus__RANDOM-bass96: relation:far|-1.562 [-5.859,2.344]|
|DEFICIT-full96__minus__RANDOM-full96: naturalquestions|0.781 [0.000,3.906]|
|DEFICIT-full96__minus__RANDOM-full96: triviaqa|0.000 [0.000,0.000]|
|DEFICIT-full96__minus__RANDOM-full96: color:near|1.562 [-2.734,6.250]|
|DEFICIT-full96__minus__RANDOM-full96: color:far|0.000 [-3.516,3.516]|
|DEFICIT-full96__minus__RANDOM-full96: number:near|0.391 [-2.734,3.516]|
|DEFICIT-full96__minus__RANDOM-full96: number:far|-1.953 [-5.078,0.000]|
|DEFICIT-full96__minus__RANDOM-full96: relation:near|-1.562 [-6.641,3.516]|
|DEFICIT-full96__minus__RANDOM-full96: relation:far|-2.734 [-7.422,1.562]|

## Large-pool historical sensitivity

The old corrected Phase12BAL reference has a different seed12107 and768 training families, versus the new seed13107 and96. Equal total supervised targets do not make this a pure cache/sampling ablation. Native comparisons below use the separately reservedalpha=.05/16 and the same fresh evaluation bank; they are a quality/cost sensitivity check, not controlled algorithm superiority.

| Efficient native / historicalBAL endpoint | Difference pp [paired interval] |
|---|---:|
|RANDOM-native96__minus__P12BAL: naturalquestions|0.781 [-6.250,7.812]|
|RANDOM-native96__minus__P12BAL: triviaqa|1.562 [0.000,5.469]|
|RANDOM-native96__minus__P12BAL: color:near|-2.344 [-10.156,5.469]|
|RANDOM-native96__minus__P12BAL: color:far|-3.125 [-11.328,5.078]|
|RANDOM-native96__minus__P12BAL: number:near|5.859 [-1.953,13.672]|
|RANDOM-native96__minus__P12BAL: number:far|3.125 [-3.906,10.156]|
|RANDOM-native96__minus__P12BAL: relation:near|-6.250 [-14.844,1.953]|
|RANDOM-native96__minus__P12BAL: relation:far|-9.766 [-17.578,-2.344]|
|DEFICIT-native96__minus__P12BAL: naturalquestions|0.781 [-6.250,7.812]|
|DEFICIT-native96__minus__P12BAL: triviaqa|0.781 [-3.125,5.469]|
|DEFICIT-native96__minus__P12BAL: color:near|-2.734 [-10.938,5.469]|
|DEFICIT-native96__minus__P12BAL: color:far|-3.516 [-11.719,4.688]|
|DEFICIT-native96__minus__P12BAL: number:near|5.859 [-1.953,13.672]|
|DEFICIT-native96__minus__P12BAL: number:far|2.344 [-4.297,8.984]|
|DEFICIT-native96__minus__P12BAL: relation:near|-7.031 [-15.234,1.172]|
|DEFICIT-native96__minus__P12BAL: relation:far|-10.156 [-17.969,-2.734]|

## Teacher/cache accounting

The ordinary680-stepB envelope has456,960 padded teacher positions; old Phase12 replay has1,606,658 (3.516×). Each new final report includes its84-step prefix, so prefixes are never added again. Cold-equivalent per-arm cost counts each unique memory input once, the unchanged natural teacher calls and a fresh528-position numerical validation call. Actual shared-cache misses/writes and the global cache construction remain separately charged. An arm reusing earlier entries does not get a free cold-cache claim. The validation also performs two extra student forward/backward pairs (2×528 padded positions), outside training counters but inside its process wall.

| Arm | Actual teacher positions incl. gate | Cold-equivalent / ordinaryB | Actual student inputs | Padded student positions | Cache bytes used |
|---|---:|---:|---:|---:|---:|
|DEFICIT-bass96|404,204|1.013157×|1,419,587|1,506,670|114,653,822|
|DEFICIT-full96|404,204|1.013157×|1,419,587|1,506,670|114,653,822|
|DEFICIT-native96|406,107|1.013157×|1,419,587|1,506,670|114,653,822|
|RANDOM-bass96|404,204|1.013999×|1,415,296|1,499,222|115,263,779|
|RANDOM-full96|404,204|1.013999×|1,415,296|1,499,222|115,263,779|
|RANDOM-native96|463,357|1.013999×|1,415,296|1,499,222|115,263,779|

Exact FP32 full-vocabulary log probabilities are stored at supervised memory positions only, with input/task key, teacher asset/config/source namespace and payloadSHA. No top-k/quantized approximation or test-answer inference is introduced. Stored bits round-trip exactly; a differently batched fresh teacher is compared using unchanged FP32 allclose and relativeL2 gates. Initial teacher maxabs0.000278473 and gradient relativeL2 6.54213e-7 pass. Cache RAM/disk is training infrastructure, not the deployed recurrent-cache saving. Natural/student context processing is still paid; fewer teacher positions alone do not prove a full-process wall reduction.

Read-only full-cache audit: 385 entries, payload hashes/allclose/negative-control rejection pass=True. Fresh teacher audit adds61,198 padded positions in49 forwards and6.995s of recorded audit computation. This cost is separate from training.

## Resource-only fresh/cold/warm ablation

Exactly three84-update resource probes share initialization, seed, objective, schedule and targets; none selects a quality model or replaces the680 endpoint. Fresh recomputes memory teacher outputs; cold constructs exact entries and warm reuses them. Construction and startup are paid. The order, single process/case and persistent compiler-cache effects limit generalization; this is not a680-step or inference-speed theorem.

| Case | Whole report wall s | Update-loop s | Student-section s | Natural teacher s | Memory teacher s | Actual teacher positions incl. gate |
|---|---:|---:|---:|---:|---:|---:|
|fresh|135.710|130.321|98.194|6.389|22.260|185,669|
|cold|135.410|129.921|97.414|6.307|19.970|89,551|
|warm|117.269|111.998|98.932|6.441|0.000|49,628|

Quiet-window observations, numerical cache audit, source versions and designated-process budget are recorded separately. No Phase12 latency is attached to these new weights; formal new Packed/Graph inference is UNTESTED without a new jointly accepted quality point.

## Bounded scientific decision

Native deficit-minus-random has no positive point gain across the six functions (−0.781 to0pp), below the frozen+2pp practical signal. Stop this particular allocation; do not tune another weighting on confirmation. Against oldBAL, the cheaper-pool native models have weaker far-relation points and unconfirmed NQ retention; cost reduction is not a universal repair. Ordinary random replay/caching remains a practical baseline with a separately priced training-resource benefit, rather than a second-paper algorithm. Full/BASS controls and the resource-only probes are complete and reported above. No1M/4M, novel loss, capacity-conflict matrix or Serving extension is triggered.

## Final resource interpretation and stop

All three resource cases have at most one observed compute context (27/27/24 samples), with no detected multi-context sample. Model-build/training report walls are135.710/135.410/117.269s for fresh/cold/warm. Cold-cache wall improves only0.221%; warm improves13.589% relative to fresh. Supervisor process spans rounded by the5s observer are139/139/124s, so library/import and polling overhead is also retained rather than hidden. The84-step pilot does not establish a full680-update speedup or an inference speed advantage. Cold construction can absorb almost all the short-run saving.

CPU read-only trajectory verification finds identical cold/warm checkpoint files and adapted parameters within the original FP32 gate versus fresh (global relativeL2 1.03782e-7, maxabs1.25449e-6), but not bitwise identity to fresh. Both schedule and targets match. This is numerical trajectory evidence, not unmeasured full-model task equivalence.

The six training arms jointly process2,486,280 actual teacher positions including their fresh gates; per-arm cold-equivalent accounting totals2,778,987. Shared construction writes117,703,607 bytes, matching the385-entry read-only cache audit. Audit work (61,198 fresh teacher positions/49 forwards) and the three probes are separately paid; neither is free reuse. Each680-step cold-equivalent arm costs1.0132–1.0140 times the ordinaryB680 teacher envelope, versus old replay3.516×, but a smaller training pool/seed and weaker far-relation results prevent an equal-quality cost claim.

Deficit-minus-random memory macro points are−0.456pp(native),−0.130pp(BASS),−0.716pp(Full): no layout reaches the prespecified+2pp signal. Full/BASS behavior supplies no new low-rank-specific conflict clue. L1 isGO for the fixed-objective cache implementation; the tested deficit allocation and an independent new replay algorithm areNO-GO. The teacher-position saving and warm short-run cost are a useful practical baseline; stable jointQA/six-function retention against the older larger-pool recipe remainsINCONCLUSIVE/endpoint-limited. No1M/4M expansion, B3/PCGrad matrix, new inference grid or second paper follows.

Final designatedGPU-process wall is4.1125h across23 completed processes, with2h30m34s first-to-last execution span. This is not exclusiveGPU utilization. Across2,911 anonymous free-memory samples the minimum is24,440MiB, with none below3GiB. Samples may overlap in time and cannot prove external-user health. All six supervisors finish and the final read-only check finds zero processes in owned frozen trees.
