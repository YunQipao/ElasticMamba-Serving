# Reproduction entry points

Use a separate frozen checkout and the exact parent/source fingerprints in `SOURCE_LEDGER.json`. Supply authorized local paths through the variables below. Do not add weights, adapters, compiled text fixtures or machine logs to Git. The paper's primary checkpoints are inherited frozen outputs, not newly selected recovery candidates.

```bash
# Paths are supplied by the operator; none are embedded in the repository.
python -m elasticmamba.phase11_recovery \
  --model "$MODEL" --basis "$BASIS" --tokenizer "$TOKENIZER" \
  --history "$LANGUAGE_BANK" --fixture "$TRAINING_FIXTURE" \
  --output "$NEW_OUTPUT" --runs B:full96:11101:680:ordinary
```

The frozen sequence-replay matrix crosses `A/B/P05/P10` with `full96/native96/bass96`. Each arm uses680 updates and263,243 actual supervised positions. Rank64 tests use `B/P10` and the separately recorded spectrum or GHOST2 coordinate map. `--order` specifies the frozen map; it must agree across training and evaluation. Full controls are named by the matched adaptation budget, so `full96` retains128 physical state coordinates while matching rank96 trainable B/C rows.

```bash
python -m elasticmamba.phase11_answer_replay \
  --model "$MODEL" --basis "$BASIS" --tokenizer "$TOKENIZER" \
  --history "$LANGUAGE_BANK" --fixture "$TRAINING_FIXTURE" \
  --order "$GHOST2_ORDER" --output "$NEW_OUTPUT" \
  --layout full96 --recipe R0 --steps 680 --microbatch 8
```

Repeat with `R05` using the identical seed and envelope. This supplement replaces language targets with actual answer targets, rather than labeling an entire replay sequence as functional supervision. Its teacher cost differs substantially from ordinary B; compare R05 to its matched R0 control first. Expansion uses the frozen independent calibration gate, never the primary confirmation bank.

```bash
python -m elasticmamba.phase11_recall \
  --model "$MODEL" --basis "$BASIS" --tokenizer "$TOKENIZER" \
  --output "$RECALL_RESULT" --evaluate fixed-full:full: "$NAME:$LAYOUT:$CHECKPOINT"

python -m elasticmamba.phase10_native \
  --model "$MODEL" --basis "$BASIS" --tokenizer "$TOKENIZER" \
  --history "$LANGUAGE_BANK" --fixture "$TRAINING_FIXTURE" \
  --benchmark "$FROZEN_CONFIRMATION" --open-limit 128 \
  --output "$QUALITY_OUTPUT" --evaluate "$NAME:$LAYOUT:$CHECKPOINT"
```

The compiler receipt specifies public-source releases, SHA256, exclusions and candidate construction. A local candidate-ranking diagnostic is not an official MRQA or open-answer score. Retain article-level paired results privately for statistical reproduction.

```bash
python -m elasticmamba.phase11_packed \
  --model "$MODEL" --basis "$BASIS" --adapter "$CHECKPOINT" \
  --quality "$EXACT_QUALITY_JSON" --quality-fixture "$FROZEN_CONFIRMATION" --layout "$LAYOUT" \
  --packed-source "$PACKED_REFERENCE_SOURCE" --batch 16 \
  --prefill 512 --decode 64 --output "$NEW_PERFORMANCE_RESULT"

python -m elasticmamba.phase11_shared \
  --model "$MODEL" --basis "$BASIS" --history "$LANGUAGE_BANK" --output "$SHARED_RESULT"

python -m elasticmamba.phase11_stats --records "$VERIFIED_RECORDS" --output "$PRIMARY_SUMMARY"
python -m elasticmamba.phase11_recovery_stats --records "$VERIFIED_RECORDS" --output "$RECOVERY_SUMMARY"
python -m elasticmamba.phase11_resource_stats --records "$VERIFIED_RECORDS" \
  --expected-assets research/phase11/receipts/asset-inputs.json --output "$RESOURCE_SUMMARY"
python -m elasticmamba.phase11_costs --records "$VERIFIED_RECORDS" --output "$PROCESS_COST_SUMMARY"
python -m elasticmamba.phase11_figures --summary "$PRIMARY_SUMMARY" --output "$FIGURE"
```

Run formal timing as independent, interleaved processes and reject contended windows. The compatible interpreter-path repeat uses the same binaries. A separately frozen Torch2.4/CUDA12.1 stack tests software-version compatibility after the primary grid. Both use the same GPU hardware and cannot establish hardware generalization. Native Full execution and protected SPAR use `phase11_packed`, with `--native-execution` or the frozen `--plans` and `--keep-full-rank-native` flags respectively. Preserve gates and failed conditions. A quality file from another checkpoint is invalid even if the layout name matches.

The final physical executor additionally compares eight fixed documents' complete-answer probabilities with stored quality output under the unchanged FP32 threshold. It records model/config/basis/order/packed-source fingerprints. Use the same confirmation fixture. `phase11_formal` launches a fresh timing subprocess, samples driver context count/memory, retains contended attempts and retries once. The primary paper uses three accepted processes per condition; sampled VRAM maxima are lower bounds. Never select the fastest retry.

The literal overlap receipt can be regenerated without exporting any text:

```bash
python -m elasticmamba.phase11_data_overlap --language "$LANGUAGE_BANK" \
  --fixtures "primary:$FROZEN_CONFIRMATION" "secondary:$RECOVERY_CONFIRMATION" \
  --output "$OVERLAP_SUMMARY"
```

For the predefined stronger shared-history checks, set `--modes gradient_accumulation checkpoint_accumulation layer_checkpoint shared_history checkpoint independent`. The first mode defines the reference. Per-layer checkpointing retains the exact objective and state computation; it is not a new learning algorithm. Run the listed conditions from the protocol rather than selecting the best result from a larger search.

Frozen public configuration summaries are under `configs/`: primary confirmation, recovery matrices, resource grid and shared-history controls. A planned row does not certify completion; consult the result and failure records.

The explicitly post-hoc conservative memory sensitivity is reproducible with `python -m elasticmamba.phase11_replay_sensitivity --recall "$ANSWER_REPLAY_RECALL" --output "$SENSITIVITY"`. Its default one million joint family resamples support the102-comparison extreme tails; it never replaces the frozen primary or per-contrast gates.

Post-hoc NQ article identity can be reconstructed with `phase11_article_provenance --help` from the pinned public original metadata, MRQA NQ release, previously authorized fixture IDs, explicit SQuAD title mapping and frozen QA fixtures. It writes hashed case/article maps to a private output directory and aggregate counts separately. `phase11_article_sensitivity` consumes those private maps and unchanged quality results; its equal-article mean is additional sensitivity, not a replacement primary estimand. No original questions or raw article mappings are published.

Shared-training summaries use `python -m elasticmamba.phase11_shared_stats --records "$VERIFIED_RECORDS" --output "$SHARED_SUMMARY"`. Incremental records are deduplicated by history/branch condition. Missing gradient checks cannot be inferred from an optimizer-close flag.

The bounded original-metadata reader is `python -m elasticmamba.phase11_nq_metadata --index research/phase11/receipts/nq-metadata-file-index.json --private-output "$PRIVATE_NQ_METADATA" --receipt "$NQ_METADATA_RECEIPT"`. It requests only pinned metadata columns using validated HTTP206 byte ranges and rejects a read above8MiB. Selected-column hashes are checked against the published audit; they are not full-Parquet hashes. The article join accepts either the official SQuAD training JSON or the local title-only receipt through `--squad-title-receipt`. Keep output examples and case/article maps out of Git.

Older Mamba releases may lack the determinism helper used by the precision kernel. The import-only fallback in `inherited/autotune_compat.py` preserves the original configuration list only in the ordinary nondeterministic mode and rejects unsupported deterministic autotuning. It changes no kernel arithmetic. The original failed old-stack preflight and the separately frozen compatibility port have distinct source manifests; passing one never accepts the other. Always rerun the unchanged FP32/probability/Graph gates.

## Executed environment scope

Primary inference uses the existing isolated project runtime: Python3.12, Torch2.7 NVIDIA25.03/CUDA12.8, Triton3.3.1, Mamba2.3.2.post1 and causal-conv1d1.6.0 on one A10040GiB. Exact fingerprints and source packages, rather than these abbreviated names, identify each frozen run. The bounded older-stack port uses the separately recorded Torch2.4/CUDA12.1/Mamba2.2.2 runtime. Metadata-column auditing additionally requires `requests` and `pyarrow`; static figures require NumPy and Matplotlib. Those are optional analysis tools, not extra online inference requirements. Do not install into or synchronize code over an active experiment environment.
