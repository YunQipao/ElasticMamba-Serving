# Article-level blind evaluation

**Sole admitted primary artifact:** SHA256 `9313d0cbd32ba167004599482e58948210308dc74e90fb8a63915fbaf606a68b`. Both earlier source-invalid cohorts and their scores remain diagnostic records, not final confirmation. Their complete matrices are not stitched into this cohort. All13 frozen model outputs have been received and verified against this exact artifact, basis and tokenizer. See`receipts/final-quality-bindings.json` and`records/article-quality-confirmation.json`.

## Recorded source isolation

Freeze320 NQ and320 original TriviaQA-Wikipedia articles, one fixed question per canonical Wikipedia page ID, with zero development/blind or cross-domain identity overlap. Original source metadata, archived MediaWiki redirects, normalized questions and full-context16-word shingles exclude recorded historical articles. The final set excludes3,095 canonical articles, including all442/48 SQuAD train/development titles,721 QuAC validation titles and100 official CoQA Wikipedia validation titles. A further local CoQA variant contributes only exclusions, never benchmark answers. Twenty-seven encoded CoQA filenames and two escaped QuAC titles are resolved through exact metadata/content checks and official redirects.

All five previous fixture catalogs are explicitly unioned (1,680 prior question IDs). A read-only execution-side audit examines14,571 historical token streams and1,731,050 tokens, including actual book language, natural/synthetic training, calibration, validation and LAMBADA. The final artifact has zero16/32-token intersections in development and blind articles. Unknown candidate identities are excluded. These checks establish recorded identity/literal-source isolation, not semantic decontamination, unknown web-mirror coverage or absence of pretraining exposure. The full provenance map and raw datasets remain private/local under their existing transfer restrictions.

The original MRQA TriviaQA-web source could not supply the audited sample and failed before model scoring. The prospectively substituted original Wikipedia evidence domain is a changed source, not direct replication of the historical web endpoint. Subsequent source-integrity failures invalidate both preliminary model-scoring batches; their costs remain charged. Source-only reserves replace ineligible articles without using model correctness, checkpoints or thresholds. All64 development objects remain byte-identical throughout, preserving the length choice.

## Capability and frozen endpoints

Separate32-article/domain Full-only development ranks71.875%/78.125% at the512 cap, with six-check Wilson lower bounds48.565%/54.919% above25%. Both also exceed the50% point requirement. The longest-passing128/256/512 rule selects512 before compressed-model confirmation.

| Source | Blind articles | History tokens min/median/max | Single-/multi-token answers | Complete candidate token sequence present | Exact gold casing present |
|---|---:|---|---|---:|---:|
|NQ|320|65 / 198.5 / 512|95 / 225|320/320|320/320|
|TriviaQA-Wikipedia|320|110 / 512.0 / 512|92 / 228|202/320|212/320|

All candidates have equal complete-token length and distinct first tokens. NQ answers span1–8 tokens; Wikipedia1–6. Canonical candidate casing and preceding whitespace can differ from source text. Mean complete-answer token log probability is the primary ranking score; first-token ranking is a separate diagnostic. Open greedy generation uses no candidates, at most12 tokens and newline/EOS stopping. These are derived local base-model tasks, not official NQ/TriviaQA open QA.

A source-only hash requests10–90% answer placement; passage boundaries clip windows, so realized positions are not uniform. Correct/absent/unrelated/far/reference-history conditions each have320 cases/domain; literal counterfactual edits have315 NQ and317 Wikipedia eligible cases. A reference-history turn supplies another span and excludes the primary answer; it is not autonomous conversation. Unrelated histories are length matched and omit gold aliases.

## Statistics and interpretation

The primary ranking family reserves alpha=.05/12 across two frozen seeds, three references and two sources, using100,000 paired canonical-article bootstrap resamples and a−5pp margin. Historical stronger-row arms are absent/UNTESTED. Report seeds separately; repeated seeds do not double the independent article count. Macro, weakest source, original-correct retention, new errors and single-/multi-token strata accompany per-source effects.

Open EM/F1 and article-control intervals are separately labeled. Historical open-EM variance suggests approximately686/473 articles/domain for80% power against BASS at true zero difference under the conservative correction;320/domain does not guarantee open noninferiority. The changed Wikipedia subdomain makes the old web variance planning-only. Ranking cannot establish open EM equivalence or prove article utilization. Candidate priors, absence/unrelated controls and response to counterfactual edits must be disclosed even if ranking noninferiority passes.

## Received primary96 results

All frozen96-dimensional primary arms have now been received from the sole admitted cohort. See`STRONG_BASELINE_CONFIRMATION.md`, `records/article-quality-96-confirmation.json` and the article-paired forest figure. The initial source-invalid outputs are not used. Point differences versus selected-row/all-row BASS are small, but four of the ten reserved available domain/reference comparisons do not meet the−5pp simultaneous lower-bound condition. In particular, neither seed passes both domains against selected-row BASS. This is completed evaluation with statistically inconclusive noninferiority, not an endpoint-access block or a demonstrated>5pp loss.

The two-domain OriginalFull reference scores67.188/76.875% with correct articles versus49.062/75.000% with no article. NewNative96 scores69.688/76.562% versus50.625/75.625%. Wikipedia is dominated by candidate/question priors and must not be treated as a strong pure-memory result. NQ shows a larger descriptive context-use effect. OriginalFull counterfactual joint success is49/315 and51/317; newNative is74/315 and64/317. These edits test local response, not general counterfactual reasoning.

All frozenState64 references have also been collected; its secondary candidate-ranking comparison passes both domain margins against matchedBASS and matchedFull, while its openEM does not pass every domain margin. No data, checkpoint, final endpoint, margin or sample size is changed based on the observed96 results.

Both final confirmation sources use Wikipedia content despite disjoint canonical articles and different source question collections. This is cross-source/article evidence, not proof of cross-genre natural-context generalization. Both known-source exclusion and the literal16-token audit leave unobserved semantic/pretraining overlap outside the claim.
