# Reproduction entry points

Use an independent frozen source tree. Supply authorized local asset paths; never add checkpoints, adapters, compiled text fixtures or machine logs to this repository. Phase11's exact checkpoints and90-process grid remain historical evidence rather than new Phase12 measurements.

```bash
python -m elasticmamba.phase12_train \
  --model "$MODEL" --basis "$BASIS" --tokenizer "$TOKENIZER" \
  --fixture "$TRAIN_FIXTURE" --history "$LANGUAGE_BANK" --output "$NEW_TRAIN_OUTPUT"
```

Default seed12101,2732 updates; `native96 bass96 full96 bass96e128 full128`. `full96` retains physical state128 and adapts only96 rows; `bass96e128` retains state96 with all128 original B/C-coordinate rows trainable. Same sampler/teacher/CE-KD/AdamW, explicitly different parameter counts. The first native process-wall budget snapshot is a contention-sensitive cost diagnostic, not exclusive GPU compute. Wider controls cannot be described as equal-parameter arms.

The article compiler consumes privately assembled provenance from pinned original source metadata, canonical MediaWiki page IDs/redirects, historical question IDs and full-passage shingle exclusions. Its raw identity map and full text stay outsideGit. The public receipts give source revisions and content hashes. If a release cannot supply the prespecified sample after exclusions, preserve the failure rather than loosen the rule.

```bash
python -m elasticmamba.phase12_benchmark \
  --tokenizer "$TOKENIZER" --provenance "$PRIVATE_SOURCE_MAP" \
  --nq "$PINNED_NQ" --trivia "$SINGLE_WIKIPEDIA_EVIDENCE" \
  --previous "$OLD_FIXTURE" --previous "$OTHER_OLD_FIXTURE" \
  --length 512 --count 320 --output "$NEW_FIXTURE" --receipt "$COMPILER_RECEIPT"
python -m elasticmamba.phase12_conditions --input "$NEW_FIXTURE" \
  --tokenizer "$TOKENIZER" --output "$FROZEN_FIXTURE" --receipt "$REFERENCE_HISTORY_RECEIPT"
```

Development is canonical-article-hash modulo8; no article enters development and blind at different lengths. OriginalFull passes the frozen corrected ability floor at128/256/512, selecting512 before blind scoring. Keep exactly320 independent articles/domain and fixed checkpoints. New TriviaQA is the originalWikipedia RC evidence subdomain, not the historical MRQA web split. Answer positions use a predetermined desired slot with boundary clipping; report actual positions. Ranking uses all tokens' mean log probability, exact-length same-document foils and1–8-token answers. Open greedy answers have no candidates in their prompt and use12-token maximum/newline-or-EOS stop.

```bash
python -m elasticmamba.phase12_quality --model "$MODEL" --basis "$BASIS" \
  --tokenizer "$TOKENIZER" --history "$LANGUAGE_BANK" --benchmark "$FROZEN_FIXTURE" \
  --output "$NEW_QUALITY_OUTPUT" --batch 16 --open-limit 320 \
  --evaluate "$NAME:$LAYOUT:$CHECKPOINT"
python -m elasticmamba.phase12_functions --model "$MODEL" --basis "$BASIS" \
  --tokenizer "$TOKENIZER" --fixture "$TRAIN_FIXTURE" --output "$DEVELOPMENT_DIAGNOSIS" \
  --evaluate "$NAME:$LAYOUT:$CHECKPOINT"
python -m elasticmamba.phase12_replay --model "$MODEL" --basis "$BASIS" \
  --tokenizer "$TOKENIZER" --fixture "$TRAIN_FIXTURE" --history "$LANGUAGE_BANK" \
  --order "$GHOST2_ORDER" --output "$REPLAY_OUTPUT" --layout native96 --recipe BAL
python -m elasticmamba.phase12_memory_eval --model "$MODEL" --basis "$BASIS" \
  --tokenizer "$TOKENIZER" --order "$GHOST2_ORDER" --output "$MEMORY_OUTPUT" \
  --evaluate "$NAME:$LAYOUT:$CHECKPOINT"
```

Use R0 as the exact target/input-envelope language replacement. BAL is ordinary balanced replay, not a new loss. Final seed12057/12037/12047 fact generation is train/development/confirmation, with separate record/query forms; legacy seeds reproduce the preserved biased pilot. Every replay sequence keeps fixed state rank. New memory candidates are complete two-word colors/relations and four-digit codes; actual token lengths are scored in full; no first-token-only score substitutes for complete answers. Repeated near/far conditions remain paired within families.

Formal physical and timing checks inherit Phase11 arithmetic through fresh-process `phase12_formal --module phase12_packed`, with the same checkpoint SHA, quality file and frozen article fixture. Set `TRITON_F32_DEFAULT=ieee`, disable TF32 and preserve original Conv/SSM/logit/Graph gates. New wider-BASS layout names are accepted by the inherited model builder. Performance waits for a quiet window; training/quality use actual memory admission and may share a GPU. Three interleaved processes are required for principal repeated speed claims. Keep allocator lifetime and timed peaks separate. No BF16, Nsight or second-GPU result is inferred from an FP32 software repeat.

Statistics: `python -m elasticmamba.phase12_stats --records "$VERIFIED_NUMERIC_RECORDS" --output "$PUBLIC_AGGREGATE"`. Primary ranking uses alpha=.05/12; open/control families are separately labeled, with their own uncertainty. Do not count two training seeds as two independent sets of articles or treat ranking equivalence as open-generation equivalence.

All source packages and approved deliveries are SHA256 checked at both ends. Do not sync into an executing source tree. Local commit only on`research/phase12`; publication/merge and a next phase require later review.

Public-source preparation is additionally exposed by `phase12_source_download trivia --kind metadata|wikipedia --index "$PINNED_FILE_INDEX" --revision bd67746ffd85804fdc6b2ec5b00222ea26f8117e`, `phase12_source_download wiki --titles "$DECODED_PUBLIC_TITLES"`, and `phase12_provenance --help`. Pass output/receipt paths explicitly. URL-percent-decode titles before the Wiki query and retain the original-to-normalized map. `phase12_provenance` normalizes underscores used as question blanks separately from Unicode letters/digits and validates conflicting canonical IDs. Keep the original failed encoded-title mapping and the subsequent ten-article zero-overlap audit when reproducing the exact historical Phase12 artifact; a corrected live query is not byte-identical to that frozen snapshot.

For the final corrected functional matrix pass `--seed 12107 --memory-seed 12057` to`phase12_replay`. Current public defaults are12107/12057. Explicit12103/12007 reproduce the preserved biased pilot, not the final recipe; immutable earlier execution packages retain their original defaults. For final independent memory use`phase12_memory_eval --seed 12047 --controls`; development curves use`--seed 12037 --count 96`. These seeds cross all four answer labels with both fact counts, and the unit test verifies training/development/confirmation balance. Unrelated-history controls match domain/load/distance and exclude the queried key. Keep no-history agreement with the original answer separate from accuracy on an answerable question. Do not treat the old load-correlated cohort as confirmation of a capacity effect.

New resource instrumentation uses`phase12_formal --module phase12_packed`; arithmetic/gates remain inherited, while explicit first-process-request stages are added. Main resource conditions and secondary cost screens are enumerated in`configs/resource-grid.json`. Timing must bind a final quality/checkpoint SHA and a clean window. Publication of either code or this manuscript still requires later authorization.


The final article provenance chain first applies`phase12_history_sources` to the existing recorded source map, full pinned QuAC/CoQA releases, SQuAD train/dev and canonical redirect mappings. Include all five previous fixture catalogs when compiling the new benchmark. Protect literal matches reported by`phase12_history_overlap` using the predeclared source-only exclusion rule, then rebuild the fixture. The sole admitted primary SHA256 is`9313d0cbd32ba167004599482e58948210308dc74e90fb8a63915fbaf606a68b`; final secondary128 SHA256 is`73561140549577fec1cda035dddf550f8814a10008e51a11c201e5e253626f83`. Earlier reviewed hashes are source-invalid historical versions, not alternative final inputs. All64 development objects remain unchanged; two secondary articles are mechanically replaced. No outcome-based replacement is permitted.

For the additional actual recovery-objective local diagnosis, pass`--objective ce-kd`. The defaultCE probe remains a separate scoped diagnostic. Task gradients use.75CE+.25KD with frozenFull teacher; record trueCE as well as objective changes after the restored QA step. Use the appropriate initializer/order for each checkpoint family.

The fixed development curves use`phase12_curves`:32 new development articles, five-token continuation and eight-token unique-cue reconstruction. GHOST2 replay curves and inherited spectral-frame process-wall prefixes require separate model-building processes; do not load frozen rows into the wrong coordinate frame. They never select final checkpoints. `phase12_memory_priors` computes question-agnostic first/last/majority controls without changing the frozen tasks or25% chance gate.

Numerical-stack scope: persistent weights and Conv/SSM states areFP32, with the inherited common FP64 transition-prefix accumulation repair in both Native andPacked paths. Do not label the comparison as unmodified stock execution or all-intermediates-FP32 arithmetic. Explicit first-request peak counters include initialization; teacher replay host-section timing can include earlier queued packing and contention.

Optional scientific figures require Matplotlib and NumPy in a separate plotting environment. Reproduce aggregate-only plots with`python -m elasticmamba.phase12_figures --reports research/phase12 --output "$NEW_FIGURE_DIRECTORY"`; a fresh output directory avoids overwriting prior artifacts.

Final aggregate-only analysis entry points are`phase12_stats` (all13 primary/secondary checkpoints),`phase12_retention_analysis` (corrected384-family bank and fixed development snapshots),`phase12_replay_quality_stats` (fixed128-article QA supplement),`phase12_historical_stats` (historical language/LAMBADA source-cluster diagnostics), and`phase12_gradient_stats` (local restored interventions). Outputs publish counts/intervals rather than individual fact/article identifiers or historical example rows. `phase12_resource_stats` additionally verifies every explicitGraph logit/cache metric, not only theGraph-pass flag, along with real-document probability/asset/checkpoint binding and clean windows. A forged passing flag with an out-of-boundGraph metric is a negative unit control. This analysis validation changes no execution arithmetic or threshold.

Latency-clock detail: the unchanged inheritedbenchmark brackets model operations with`torch.cuda.synchronize()` and host`time.perf_counter()`. It measures synchronized model-request elapsed including launch overhead, not isolatedCUDA-event kernel time. The same clock/modes apply to every Full/native/rotated process; no timing arithmetic is changed during the frozen grid.
