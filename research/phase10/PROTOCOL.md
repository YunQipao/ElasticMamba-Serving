# Phase 10 protocol

Frozen before Phase 10 evaluation. Parent `d6f947d78e3beac74668bc81a8e4e5b1bb146406`.

## Recovery

Mamba2-370M is the primary model. Mamba2-130M is a separate scale check. Preserve the residual stream, heads, D skip, and inner width. Compare base Full with fixed native coordinate cuts, fixed post-Conv/SiLU BASS, recovered native models, recovered BASS and adapted Full. The 370M historical coordinate initializer is the BASS-spectrum diagonal approximation. The 130M historical mapping is a GHOST-derived prefix with a deterministic complement. Report any separately calibrated official baseline under its own label.

At each rank all paired student arms update the same count of B/C input projection, Conv and bias entries. For BASS and Full, update the corresponding original coordinate rows and freeze the rest. BASS retains the online orthogonal map, which changes the function class and the training cost. The teacher is the same original Full. Use the Phase 9 single-source B and language-only A, plus targeted task-slot replacements for Phase 10's functional comparisons. Inherited optimizer and objective are AdamW at 1e-4, grad norm 1, .75 CE and .25 teacher KL. Prefix budgets are 84, 680 and 2,732 steps, keyed by actual supervised positions. Predeclare the 370M 96 B triplet at 680 and 2,732 steps, a 64 B screen, and an independent seed for the core 96 pair at 680 if resources allow. Decisions about further 64 training use the separate calibration/development fixtures. Any unconditional 64 runs must be labelled diagnostic and bounded.

## Evaluation

Freeze NQ and TriviaQA held-out documents after excluding all available Phase 9 contexts, clusters and query IDs. Preserve previously reported LAMBADA and language as longitudinal diagnostics. Use same-context, lexical type- and answer-length-matched foils, full-answer mean log probability, open greedy EM/F1, no passage, shuffled unrelated passage and counterfactual controls. Test independent and continuous histories separately where a document has several native questions. Report cluster-unit paired effects with domain-stratified resampling, a 95% interval for each comparison and simultaneous intervals over primary quality contrasts. Phase 9 discordance informs sample size. At least 128 documents per source is the target for full-answer ranking and 64 per source for open scoring. Size actually available and model ability determine the resolvable effect, including whether a −5pp equivalence margin has adequate precision. Keep per-domain, pooled, and weakest-domain results.

Primary recovery contrasts are 370M 96 native B vs the fixed same-rank native, vs budget-matched rotated BASS B, and vs matched adapted Full, with 262k and 1M reported separately. The 64 screen is an independently labelled exploratory tier. L3 allows a reliable quality gain at equal resources, an actual resource gain with compatible quality, or a smaller capacity at compatible quality. An inconclusive pairwise difference cannot establish equal quality. Deployment keeps the historical language upper bound of +0.1 NLL, simultaneous memory lower bounds of −5pp, a capable Full, and the original FP32 Prefill/Decode/Conv/SSM/Graph gate.

## Allocation, interaction and measuring resources

Compare uniform96 with 64/128 at the same actual Conv+SSM allocation, including calibrated protected layers, seeded random allocation, reversed protection and a frozen SPAR-style rotated comparator. No held-out questions may select a protection plan. Treat averages over native and rotated states as equal budgets only after measuring Conv and SSM separately. Check each execution shape and tile.

For functional interaction, compare QA-only and reconstruction-only with their joint and LM baselines, reusing training slots or replacing omitted supervision with matched-length natural language. Report paired QA, continuation and reconstruction differences versus the same control as a function of capacity and repeat with an independent scale where feasible. Generic task specialization alone supports only an empirical finding.

Measure CUDA request latency on the same fingerprinted checkpoints used in quality tests with independently repeated, interleaved process runs. Report actual buffers, active Conv/SSM, adapter storage, rotation matrices, workspace/graph memory, TTFT, TPOT, throughput and request latency when available. Treat pause-state payload quantization and active recurrence quantization as separate lifecycles. BF16 and hardware HBM/L2 counters retain their previous BLOCKED status.

## Frozen addendum before blind scores

- NQ and TriviaQA use 128 documents each, with 64 hashed documents per source for open greedily generated answers. The 64 readiness screen uses only Phase 9's SQuAD/NewsQA validation split. Advance if the early native checkpoint improves full-answer ranking by at least 5 pp, or improves continuation NLL by at least .15 with ranking within 2 pp of its initializer. Both arms of every follow-up train from the same initial layout and seed, with the same number of steps.
- Primary intervals cover the six 370M rank96 B comparisons (three endpoints against the same checkpoint at each of 680 and 2,732 steps) with two-sided Bonferroni per-contrast levels of 1−.05/6. The primary outcome is full-answer ranking, with a common .25 chance reference. For an illustrative paired discordance of .20–.25, 256 document clusters give approximately 8–9 pp minimum detectable absolute difference at two-sided α=.05 and 80% power, or 10–11 pp after the six-way correction. Report newer measured discordances and actual interval precision. Absence of significance alone establishes neither equivalence nor inferiority.
- Phase 10 uses old B for the core recovery results. For functional interaction, arm Q keeps only QA task slots, R keeps only reconstruction, and J keeps both. All omit continuation task slots and replace them with same-length ordinary LM supervision. A uses only LM. Keep the seed, overall positions, B/C trainable rank of 96 per layer, identical allocation and common language identical across ranks in this diagnostic. Study rank96/128 at both scales and rank112 at 370M. Analyze QA, continuation and reconstruction with cluster-paired differences-of-differences, including raw per-source scores and a corrected interval for each objective/function pair.
- Compare 64/128 layer assignment to uniform96 on identical physical Conv+SSM bytes. The SPAR spectral control accounts for its unreduced Conv by lowering its aggregate rank accordingly. Test batches 1, 16 and 32 and negative allocations. The 1M core Packed variants enter a three-process round for each batch, rotating order. Probe quantities for unqualified quality checkpoints are conditional cost measurements.

The fresh synthetic bank contains 288 fact families, 96 for each of color, number and relation. Each family repeats with four versus twelve facts, an equal filler block placed before or after the facts, and independent versus sequential-gold prompts. The six primary synthetic contrasts use independent queries, with both fact loads first averaged within family, and original Full as reference. Corrected uncertainty accounts for the six tests and the Full's chance-floor checks. Sequential diagnostics and load effects stay separate. CoQA uses at most five original turns of 100 held-out articles, gold previous turns without target-phrase duplication, and complete passages of at most 420 tokens. The shared-history probe uses the same frozen targets and optimizer updates on sampled 256- and 1,024-token prefixes at 2/4/8/16 branches. Report largest tested batch and OOM rows separately from any estimate of maximum batch.

A source-only inventory before any outcome showed 61 eligible 128-token development windows. The calibration takes the first 60 by the frozen source order (40 NewsQA and 20 SQuAD). The original pre-start job that required 64 was canceled before it saw a GPU or a model score. Store development outputs outside the blind output directory. Use native coordinates in full-rank SPAR layers after the orthogonality and same-coordinate gate.

The 370M rank64 development trigger passed before its blind scores were available. Freeze a bounded cost screen of the resulting 262k native64 and BASS64 checkpoints, two separate process rounds in reversed order at batches 1/16/32. Both must have blind scores and pass established FP32 execution gates. Layout timing without matched-quality evidence will remain a cost screen.

A separate CUDA workload appeared after the primary 96 matrix was complete. Preserve affected exit codes and initial measurements. Pause the project-owned shell and yield the active GPU worker, with a read-only device monitor requiring consecutive idle observations before resumption. Measure the potentially affected static shapes again in a separate checkout. Time the trained protected and uniform 96 checkpoints on the matched 262k seed before deciding any nonuniform advantage.

## Reproduction after the freeze

Obtain the model weights, historical training fixtures, and BASS basis fingerprints from [the source ledger](SOURCE_LEDGER.json). Set `EMS10_MODEL`, `EMS10_TOKENIZER`, `EMS10_LANGUAGE`, `EMS10_TRAINING`, `EMS10_BASIS`, and `EMS10_BLIND` to locally verified paths. The public data URLs and compiled holdout fingerprints are in `receipts/`. A path labelled `EMS10_OUTPUT` denotes a fresh local run directory. Private weights, adapters and tokenized fixtures stay on the execution host.

```sh
python -m elasticmamba.phase10_native \
  --model "$EMS10_MODEL" --tokenizer "$EMS10_TOKENIZER" \
  --history "$EMS10_LANGUAGE" --fixture "$EMS10_TRAINING" --basis "$EMS10_BASIS" \
  --output "$EMS10_OUTPUT/train" --basis-check \
  --runs B:native96:10101:2732:ordinary B:bass96:10101:2732:ordinary B:full96:10101:2732:ordinary

ems10_checkpoint="$EMS10_OUTPUT/train/B-native96-10101-ordinary-2732.pt"
ems10_arm=B-native96-10101-ordinary-2732
python -m elasticmamba.phase10_native \
  --model "$EMS10_MODEL" --tokenizer "$EMS10_TOKENIZER" \
  --history "$EMS10_LANGUAGE" --fixture "$EMS10_TRAINING" --basis "$EMS10_BASIS" \
  --benchmark "$EMS10_BLIND" --output "$EMS10_OUTPUT/quality" --old-metrics --open-limit 64 \
  --evaluate "$ems10_arm:native96:$ems10_checkpoint"

python -m elasticmamba.phase10_packed \
  --model "$EMS10_MODEL" --basis "$EMS10_BASIS" --packed-source "$EMS10_PACKED_SOURCE" \
  --adapter "$ems10_checkpoint" --quality "$EMS10_OUTPUT/quality/$ems10_arm-quality.json" \
  --layout native96 --batch 16 --prefill 128 --decode 128 --seed 10452 \
  --output "$EMS10_OUTPUT/perf/$ems10_arm-16b-r1.json"
```

The last step requires the CUDA environment from the source ledger and the historical Packed source with the recorded fingerprint. Rotate layout order at each batch and process round as specified above. Use `phase10_stats` on structured job records and `phase10_figures` to render summary plots with Matplotlib. Per-example measurements stay in the separately verified evidence archive.
