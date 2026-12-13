# Phase13 reproduction entry points

## Frozen scope

Basecommit4edb30a8ea4d5c2ee72ee4c3e71b68daf54bfa02, branchresearch/phase13. `EXPERIMENT_LOCK.json` records assets, seeds, parents, target counts, objectives and numerical rules; `receipts/frozen-package-ledger.json` identifies the six immutable execution packages. The optional fresh-teacher resource mode is a later source version; `receipts/replay-core-parity.json` identifies the unchanged cache/task-core ASTs. Never replace code in an active package.

MainA reuses the frozen Phase11/12 aggregates. From the repository root, with NumPy/Matplotlib and PyTorch for numerical tests:

```bash
python -m elasticmamba.phase13_evidence_audit --output "$NEW_AUDIT_JSON"
python -m elasticmamba.phase13_figures --output "$NEW_FIGURE_DIRECTORY"
python -m unittest discover -s tests -v
```

The evidence audit also emits aCSV ledger. These aggregate checks need no model, GPU or raw private archive. Output directories for figure generation must be new.

## Authorized model-side reconstruction

Use independently authorized model/tokenizer/basis/order fixtures and verify the complete hashes in the experiment lock, inherited ledgers and endpoint compatibility receipt. Exact assets are not distributed here. The latest accepted execution environment is inherited unchanged; no dependency/model download or old-repository edit is required for this phase. The supplementary article compiler excludes recorded canonical IDs, questions and preselection16-token overlaps before any model outcome; the final fixture hash is in the protocol.

```bash
python -m elasticmamba.phase13_benchmark --help
python -m elasticmamba.phase13_interpolation --help
python -m elasticmamba.phase13_select --help
python -m elasticmamba.phase13_standalone --help
python -m elasticmamba.phase13_replay --help
python -m elasticmamba.phase13_cache_audit --help
```

The interpolation module evaluates all five alphas only on development, then the separately frozen selectedalpha.75 and endpoint controls on confirmation. The standalone module verifies parent release, a single merged model, all Prefill/Decode/Conv/SSM gates and actual unique storage. Its reference convolution history differs from the four-slot timed SSU cache; do not copy its bytes into the Packed table.

The replay module fixes680 updates and seed13107 acrossRANDOM/DEFICIT andnative96/full96/bass96. Current CLI default exact-cache mode preserves the earlier training objective; resource-only84-step fresh/cold/warm cases do not select quality endpoints. Actual shared-cache construction, cold-equivalent per-arm work, fresh validation and all-cache audit are separately charged. The cache itself, checkpoints, source text and machine logs remain private. Safe deidentified numerical exports are schema-validated and rehashed rather than copying a restricted archive.

With those approved numerical exports and their safe-export manifest:

```bash
python -m elasticmamba.phase13_statistics --records "$APPROVED_NUMERIC_RECORDS" --output "$NEW_STATISTICS_JSON"
python -m elasticmamba.phase13_accounting --records "$APPROVED_NUMERIC_RECORDS" --manifest "$APPROVED_EXPORT_MANIFEST" --output "$NEW_ACCOUNTING_JSON"
```

Statistics pair exact article/fact-family keys and reject mismatches. MainB families and endpoint scopes are independent of the unchanged Phase12 main trial. All six final training reports include their84-step prefixes; do not sum them twice. Process-wall aggregation counts simultaneous designated GPU processes separately, excludes CPU admission waits and is not exclusive-GPU busy time. Formal inference timing for new interpolated/replay checkpoints remainsUNTESTED unless explicitly validated; legacy timing cannot be reassigned by equal shape.

## Manuscript and delivery

`paper/main.md` is the scientific source. `paper/render_manuscript.py --font-dir "$DEJAVU_TTF_DIRECTORY" --output "$NEW_REVIEW_PDF"` uses ReportLab to create a generic reviewPDF; render and inspect every page after final edits. No venue-template compliance is implied. `paper/SUBMISSION_PACKAGE.md` and `paper/REPRODUCIBILITY.md` state authorship/access/approval requirements.

Final public-tree synchronization uses only the local committed source/manuscript/aggregate tree, a new non-overwriting destination, archiveSHA and per-fileSHA checks. It includes noGit history, weights, adapters, raw data, private archives, keys or machine logs. No push, merge, actual submission, new repository or automatic next phase is authorized.
