# Transfer study receipts

Start at [the summary](../SUMMARY_ZH.md). The earlier Phase 13 study uses a separate lock and protocol. This extension uses [T1–T8](../HYPOTHESES_AND_PREREGISTRATION.md). Each amendment follows its triggering discovery. The hashes in [lineage](lineage.json) identify the exact source archive, frozen protocol revision and runner for each queue, including the partially admitted transfer-path queue. Its remaining roles completed in transfer-path2. The final Git tree includes later tests, analysis and optional modes. No running tree was updated.

## Reproduce

Use the repository FP32 environment with PyTorch, tokenizers and NumPy. The CPU checks require no model downloads.

```sh
python -m elasticmamba.phase13_kernel
python -m unittest discover -s tests -p 'test_phase13_transfer.py'
shasum -a 256 -c research/phase13/TRANSFER_SHA256SUMS
```

[config.json](config.json) maps each role to a module, model size, layout, mode and required hashes. Every module accepts model directory, basis, tokenizer, role, layout, mode, seed and a fresh numeric output path. Model directories need config.json and pytorch_model.bin. Supply --order for non-null order hashes and --saved for non-null input hashes. Use approved artifacts matching [the cost ledger](cost.json), the [Phase 12 receipt](../../phase12/receipts/final-quality-bindings.json) and [replay metadata](../../phase12/records/balanced-replay-training-costs.json). full64 means physical 128 with 64 rows adapted. The following is one P10 example.

```sh
python -m elasticmamba.phase13_transfer --role native64 --layout native64 --mode core \
  --model "$M370" --tokenizer "$TOK" --basis "$BASIS370" --order "$ORDER64" \
  --saved "$P10_NATIVE64" --output "$FRESH/native64.json"
```

Training and validation require --history with the Phase 8 token bundle, --fixture with Phase 9 validation, --steps 64 and --arm from config. Supply the fixture for challenge runs too. Keep the P10 teacher named P10-full64-11101-ordinary-2732.pt beside its original student files. The protected role computes the calibration and allocation before fitting. Derived roles use from_role and verify the corresponding artifact SHA. The training save path replaces the numeric extension with .pt. Refuse to reuse existing output names. Run in approved private storage. Never check those files in.

For analysis use Python 3.12.14 and NumPy 2.3.5. The private root holds transfer-*/ROLE.json plus _ROLE.json with start, end and sha256, and _summary.json for queue completion and sampled minimum free memory. Timestamps use UTC. No private files are part of this checkout.

```sh
python -m elasticmamba.phase13_transfer_stats "$PRIVATE_RECEIPT_ROOT" "$NEW_SUMMARY_DIRECTORY"
```

The nine aggregate outputs are cost, discovery, position-effects, interventions, read-paths, challenge, training, capture and exchange. Arrays for intervals are estimate, lower, upper. Path trace columns are write outer-product norm, mean decay, mean absolute B/C inner product, first-answer half-contrast norm and whole-query half-contrast norm. Intervention norms are written displacement, pre-query displacement, transported displacement, remainder, mean decay and relative norm mismatch. Training curve block columns are base loss, auxiliary loss including zero on ineligible steps, eligibility, pre-clip norm, teacher response difference and student response difference. Switch arrays for path interventions use base, last, query and noise in that order. T6 counts are neutral and overlap. T8 counts are neutral, early and late. Times in the cost file are process accounting only.

The separate authorized archive preserves all 72 numeric records, queue source tarballs, metadata, configuration, historical inventory and their hashes. Execution-side weights and logs remain at origin. The public aggregates and checksums support inspection, with full retraining dependent on those authorized assets.
