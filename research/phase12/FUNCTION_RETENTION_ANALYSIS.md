# Function-retention analysis

## Diagnosis before coordination

Use16 independent development document/fact bundles, with separate B/C andConv gradients, signed cosines, norms, and actual post-QA-step changes in color, number, relation, continuation and cue-specified reconstruction loss. Restore parameters after every intervention. A small loss change and a gradient cosine are local diagnostics, not proof of permanent functional modules or low-dimensional capacity limits. Full128 and native96 are both tested; do not attribute every training regression to compression.

The initial probe's reconstruction target disagrees with its prompt. Preserve that failure and exclude this row. Its remaining median QA–color/number/relation cosines are positive in both models and do not trigger the predeclared stable-conflict gate. The corrected cue-based two-seed probe completed on the same16 independent bundles per model. StandardPCGrad is conditional, currently UNTESTED, not scientifically rejected.

## Bounded ordinary replay

A corrected680-update matrix compares R0 versus BAL in matched Full128/native96/BASS96 from GHOST2-statistic initializers. Seed12107 and orthogonal training fact seed12057 replace the explicitly failed load/label-confounded pilot. Both receive263,243 targets, identical input-length envelopes, actual-width microbatches of4 and identical frozen teacher calls. BAL replaces25 of each512-target language step with multi-token answers; R0 uses length-matched language replacements. Dynamic padding reduces processed positions relative to oldR05 but does not automatically reduce teacher-forward count. Report actual quantities and GPU-contention-sensitive wall separately.

Training uses768 distinct families andRecord format; development96 families usesEntry format/seed12037; confirmation384 families usesManifest format/seed12047, with128 independent families/task and paired near/far conditions. Both4/8 fact loads cross every answer label. Random queried records, four-digit codes and two-word colors/relations prevent first-token recall from substituting for complete-answer quality. No-history and matched-load unrelated histories are answer-match controls. Near/far move filler as well as delay, so they are not a pure causal forgetting-time manipulation.

## Inference and stopping

Three BAL-minus-R0 contrasts across six endpoints use alpha=.05/18; other named contrasts use explicitly separate six-endpoint families. OriginalFull ability is checked per endpoint against25% with simultaneous correction. Failure of that floor prevents a pretrained-function preservation claim, although learned task comparisons may remain descriptive. The64-article/domain QA-retention supplement is fixed and separate from model selection. HistoricalR05/P10 differ in seed, initializer and teacher cost and are strong references, not fully crossed same-budget arms.

No1M/4M extension is automatic. Gains covered by ordinary sampling/replay are prior art; they do not justify a second algorithm paper.

## Results

Corrected two-seed CE probes are complete; `records/development-gradient-summary.json` records per-task/group cosines, gradient norms and true local loss changes. Native near-zero/positive median QA-number alignment differs from matchedFull by seed; neither model has uniformly adverse color/number/relation alignment. Continuation is weakly antagonistic more often, including inFull. This does not establish an extra compression-specific conflict. The completeCE/KD objective is a separately prepared bounded probe, not silently inferred fromCE.

All six corrected R0/BAL endpoints completed680 updates. The384-family complete-answer confirmation is complete. Native96 improves across all six point estimates; five of six18-family-corrected intervals exclude zero.

| Endpoint | R0 Native % | BAL Native % | BAL−R0 pp [simultaneous interval] |
|---|---:|---:|---|
|color:near|42.188|58.594|+16.406 [+4.688,+28.125]|
|color:far|41.406|62.500|+21.094 [+10.156,+32.900]|
|number:near|53.906|65.625|+11.719 [+0.781,+23.438]|
|number:far|50.000|71.875|+21.875 [+10.156,+33.594]|
|relation:near|43.750|51.562|+7.812 [-2.344,+18.750]|
|relation:far|44.531|60.938|+16.406 [+4.688,+28.906]|

Full and BASS also improve: this supports ordinary replay as a training solution, rather than a new compression-specific algorithm. Native BAL exceeds its unrelated-history answer-match control by25.78–48.44pp, with every separately corrected lower bound positive (13.28–34.38pp). Thus the improved endpoint uses history beyond an absent/unrelated context, although first/majority-fact priors and the limited four-answer vocabulary still constrain the claim. Natural-QA retention and fixed development curves are reported below; these memory gains alone do not establish removal of the QA–memory tradeoff. No1M/4M extension is triggered.

Question-agnostic controls reach40.625/44.531/44.531% by always selecting the first fact's color/number/relation, and41.797/47.656/49.414% by majority answer with uniform tie resolution. Full's currently received complete-answer scores are in this general range. Thus, even corrected25% chance-floor acceptance would not on its own demonstrate queried-record retrieval. Report no-history/unrelated controls and task priors, without changing any frozen gate or confirmation samples. The statement is an interpretation limit, not post-outcome task redefinition.

Cost interpretation: the replay teacher timer ends with device synchronization but begins after packing without its own pre-section synchronization. It can include previously queued packing/optimizer work and contention; it is a host-section diagnostic, not pure teacher-kernel duration. Exact processed positions and forward counts supply the teacher-budget comparison. The immutable executing package retains its original accounting code; this limitation is not silently corrected after training.

## Completed actual-objective diagnostic

The supplementary .75CE+.25KD intervention completed on frozenBAL-native96 and matchedFull. It is not the same initializer/checkpoint comparison as the historical two-seedCE probe.

| Model | QA–number median cosine / negative bundles | QA–continuation median cosine / negative bundles | Adverse number / continuation CE changes |
|---|---|---|---|
|native_bal|-0.00420 / 9/16|-0.00652 / 10/16|9/16 / 10/16|
|full_bal|-0.01310 / 9/16|-0.00611 / 9/16|9/16 / 9/16|

Numbers have9/16 negative bundles in both models, below the60% component. Native continuation has10/16 negative and adverse trueCE bundles, providing a small local antagonistic signal; Full has9/16. Color/relation medians remain positive. This is not stable evidence of an additional low-rank-specific mechanism across seeds. StandardPCGrad remains UNTESTED in the bounded closeout, not disproven or claimed unnecessary. No automatic extra training follows this supplementary probe; ordinary replay already supplies the funded function-retention comparison. Individual normalized task gradients are not the exact weighted AdamW minibatch update.

## Fixed natural-QA retention supplement

The six corrected final checkpoints have completed the frozen64-article/domain supplement; historicalR05 references remain separately labeled. NativeBAL−R0 ranking is0.000pp[−6.250,+6.250] onNQ and−1.562pp[−9.375,+4.688] onWikipedia (alpha=.05/6). Thus the point cost is modest but the−5pp domain-level retention condition is not confirmed. OpenEM differences are0.000[0.000,0.000] and+1.562[−4.688,+9.375]. BASS ranking point changes are0/0pp andFull+1.562/+1.562pp; FullWikipediaopenEM falls−3.125pp[−9.375,0]. Neither a population-wide no-forgetting conclusion nor elimination of the functional tradeoff follows.

Zero-width empirical bootstrap intervals arise when all64 observed correctness differences are zero; they are not proof of exact population equality. With no observed harmful changes, a conservative binomial bound on unseen harm probability is1−(alpha/2)^(1/64)=8.21% at this correction. This sensitivity clarifies small-sample limitations without replacing the frozen bootstrap or changing any acceptance gate. The large complete-answer memory gains and small observed QA point changes justify ordinary replay as a useful bounded baseline, while stronger universal retention remains unconfirmed. No1M/4M extension is run.

## Actual replay cost

All six corrected arms use263,243 supervised positions,1,409,654 actual input positions,1,606,658 padded teacher positions and2,720 teacher forwards. The replay/replacement answer budget is12,750 positions, with4,250 per color/number/relation task; common language is248,370, naturalQA763, continuation680 and reconstruction680. Identical processed-shape envelopes and teacher calls apply withinR0/BAL and across the three layouts. Training still differs from the ordinaryB envelope: its680-step counter has456,960 padded teacher positions and680 forwards, so replay processes3.516times as many teacher positions and4times as many calls. All-row recovery is not present in this BAL matrix.

Against historicalR05's4,455,360 teacher positions,2,077,423 actual inputs and2,210 forwards, dynamic batching reduces the first two by63.94% and32.14% while increasing forward count23.08%; formats/seeds are different, so this is accounting, not a controlled end-to-end training-speed proof. Observed R0/BAL walls vary28.6–44.1 minutes under changing contention. The host teacher-section timer is not pure teacher-kernel time.

## Retention and new learning on the same fact families

| Endpoint | OriginalFull correct | R0 retained / new error / newly correct | BAL retained / new error / newly correct |
|---|---:|---|---|
|color:near|53/128|49 / 4 / 5|49 / 4 / 26|
|color:far|55/128|48 / 7 / 5|51 / 4 / 29|
|number:near|59/128|53 / 6 / 16|57 / 2 / 27|
|number:far|59/128|53 / 6 / 11|59 / 0 / 33|
|relation:near|50/128|43 / 7 / 13|42 / 8 / 24|
|relation:far|49/128|39 / 10 / 18|43 / 6 / 35|

For example, far-number retention rises53/59→59/59 and newly correct cases11→33, while near-relation retention falls43/50→42/50 despite higher total accuracy. Thus overall learning and preservation need separate counts. These are descriptive conditional outcomes against a weak, prior-sensitive reference; near/far reuse families and are not independent replications. Held-out query surface forms are tested, but genuinely new semantic relation types, larger answer vocabularies and autonomous multi-turn memory are not established by this suite.

Resource binding: correctedBAL/R0 checkpoints are quality/development diagnostics here. The accepted main timing pairs use B-seed12101 Native96 and P10-seed11101 Native64 with their own quality SHA, never the higher-memory-scoring BAL weights. FormalBAL CUDA/Graph/timing remains UNTESTED; no speed is borrowed from an equal-shaped model.

## Frozen development trajectories and historical diagnostics

On32 separate development articles, nativeR0 QA is71.875% at84 steps and68.750% at680, while continuation NLL improves1.62672→1.56154 and reconstruction2.16493→1.47486. NativeBAL follows the same QA points, with continuation1.62909→1.57556 and reconstruction2.15983→1.44569. Better reconstruction does not imply uniformly improved QA. These trajectories do not trigger1M/4M expansion.

The separate inherited-spectral-frame1M nativeB endpoint scores75% developmentQA, continuation1.63652 and reconstruction1.26966. Prospective native-process-wall-budget prefixes score71.875% QA for both selected-/all-rowBASS and selected-rowFull, and75% for widerFull. Prefixes use32 documents under changing contention; this is not equal exclusive-GPU compute or final confirmation.

Historical fixed LAMBADA is100/192 for newB-native96,98/192 for selectedBASS,96/192 for all-rowBASS,105/192 for matchedFull and109/192 for OriginalFull. NativeR0/BAL both score105/192. The small historical NLL bank comprises64 SQuAD paragraphs clustered into23 sources, not a new held-out book/generalPPL confirmation. NativeB deltaNLL is+0.019457; replayR0/BAL +0.020389/+0.013126. Full diagnostic intervals and source-cluster scope are in`records/historical-diagnostics.json`. These secondary observations cannot establish universal language noninferiority.
