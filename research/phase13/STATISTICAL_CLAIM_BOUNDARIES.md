# Statistical claim boundaries

This is an audit of frozen estimates, not a new trial or sample extension. `records/frozen-endpoint-ledger.json` andCSV enumerate54 domain-level rank/EM/F1 contrasts with actual layouts, checkpointSHA, means, bounds, alpha and original margin. F1 stays descriptive: this audit invents no F1 acceptance gate.

## Four inconclusive Phase12 primary rank contrasts

| Native seed / reference | Source | Difference pp | Simultaneous interval pp | Classification |
|---|---|---:|---|---|
|10101 / selected-rowBASS96|TriviaQA-Wikipedia|−1.875|[−5.625,+1.562]|INCONCLUSIVE|
|12101 / selected-rowBASS96|NQ|−1.250|[−5.938,+3.438]|INCONCLUSIVE|
|12101 / matchedFull128|NQ|−1.250|[−5.625,+3.125]|INCONCLUSIVE|
|12101 / all128-rowBASS96|NQ|−1.875|[−6.250,+2.188]|INCONCLUSIVE|

All four cross the frozen−5pp margin and zero; none supports a deficit beyond5pp. Failing to establish noninferiority is not proof of equivalence or inferiority. The remaining six available primary contrasts meet their original bound. Two untrained historical all-row arms remain UNTESTED; no favorable replacement of seed, source, model, margin or sample size is used.

Phase11 reserves alpha=.05/4 for its four primary rank contrasts. Its openEM/F1 bounds are uncorrected95% descriptive intervals, as verified in`phase11_stats.py`; they cannot be mislabeled simultaneous four-comparison bounds. Phase12 reserves alpha=.05/12 for twelve possible primary rank contrasts (ten available), and separately reports secondary openEM/F1 at the same per-contrastalpha. The latter reuse the same articles; they are not an independent dataset or a joint95% guarantee across rank, EM, F1 and every other family. Six native-vsBASS EM domain bounds meet−5pp, but they do not turn the primary joint ranking statement into a pass. The positive stronger-BASS macroEM interval is a secondary same-article signal, not a replacement primary outcome.

State64's separate four-contrast secondary ranking family passes both sources versus matchedBASS/Full. Its Wikipedia openEM lower bound versusBASS is−6.875pp, so ranking cannot establish its open-answer noninferiority. Recipes/seeds/initializers and multiplicity differ across96/64; different acceptance statuses are not evidence that lower rank is intrinsically better.

## Other boundaries

LanguageNLL/LAMBADA, exact fact recall and continuous-query endpoints remain separate. Historical NLL is a small64-paragraph/23-cluster SQuAD diagnostic, not newly blind general book perplexity. New multi-token memory and old single-token/first-record suites differ in distribution; their raw differences cannot isolate compression capacity. The six-dimensional replay family uses independent fact families, with paired near/far observations, rather than counting both distances as extra samples. A zero empirical bootstrap width with no discordances does not prove zero population risk.

Native96/BASS96 use almost the same state bytes. Large24.25%/48.49% cache savings are relative toFP32Full, not same-rankBASS or an active quantizedFull. Process min/max ranges are not statistical confidence intervals. The frozen≥5% median/positive-every-round rule is a practical repeatability gate, not a general significance test. The old4.912% stack result remains below5%. Main warm requests exclude tokenization, sampling and a Serving scheduler; lifecycle and cold costs remain visible.

All new Phase13 B results use separately registered supplementary data/families and selection rules. They cannot repair Phase12's primary confirmation retroactively. MainA readiness is independent of those exploratory recipes.
