# Training versus compression regression

The original Full and the matched A/B/P05/P10 matrix are now evaluated on all288 new fact families. Every family has two fact loads, near/far distance and independent/sequential-gold lifecycles. Repeated conditions are clustered within the family. The table uses independent requests; complete paired intervals, per-load results and original-correct/error counts are in [the aggregate record](records/sequence-replay-memory-summary.json). Physical Full128 is named`full96` in artifacts because it matches the96-row adaptation budget.

| Model / recipe | Near color % | Far color % | Near relation % | Far relation % |
|---|---:|---:|---:|---:|
| Original Full128 |92.708|70.313|68.229|35.938|
| Adapted Full128 / A |90.625|71.875|69.271|33.854|
| Adapted Full128 / B |84.375|76.563|84.375|47.396|
| Adapted Full128 / P05 |90.104|81.771|89.063|51.042|
| Adapted Full128 / P10 |91.146|85.938|90.104|54.688|

B Full loses8.333pp near-color accuracy relative to original Full, with a six-endpoint-adjusted paired interval[−16.667,−1.042]pp. This replicates the existence of training-associated functional regression at370M on a new bank. The same model improves other functions; there is no uniform forgetting claim. A Full's near-color change is−2.083pp[−5.729,+1.042]. B−A near-color is−6.250pp with an interval crossing zero, so the present comparison does not isolate a significant causal penalty of the natural-task mix versus language-only adaptation.

P05/P10 Full improve near-color accuracy over B by5.729pp[+1.562,+11.458] and6.771pp[+2.083,+12.500]. These intervals adjust the six independent-request endpoints within each contrast; no simultaneous across-all-recipes claim is made. P10 Full remains−1.562pp[−8.333,+4.688] versus original Full, so reversing the point-estimate loss does not establish−5pp noninferiority.

## Compression contributes a separate deficit

B Native96 scores77.604% near-color, compared with90.104% for equally trained BASS96 and84.375% for equally trained Full. Native−BASS is−12.500pp[−20.833,−4.688]. Thus the original-Full regression cannot explain every native/rotated difference.

P10 Native96 reaches89.583% near-color, a gain over B of11.979pp[+5.729,+18.750]. Its difference from P10 BASS96 is−3.125pp[−9.375,+2.780], so the matched noninferiority claim remains unconfirmed on this endpoint. Replay closes the point-estimate deficit; it does not establish general equivalence.

The secondary near-color difference-in-differences is+9.375pp[+3.125,+16.146] against BASS and+5.208pp[−2.083,+12.500] against Full. These are recipe- and endpoint-specific interactions, with six endpoints adjusted per interaction. They do not establish a universal low-rank-specific effect or a new replay algorithm.

## Original-correct retention decomposition

Near-color has192 aligned load-specific observations from96 independent fact families. Original Full answers178 correctly. The counts below describe those paired observations; inference still resamples the96 families, not192 independent cases.

| Model / recipe | Retained original correct | Retention % | New errors | New correct |
|---|---:|---:|---:|---:|
| Full128 / B |158/178|88.764|20|4|
| Full128 / P10 |168/178|94.382|10|7|
| Native96 / B |145/178|81.461|33|4|
| Native96 / P10 |166/178|93.258|12|6|
| BASS96 / B |166/178|93.258|12|7|
| BASS96 / P10 |170/178|95.506|8|8|

The native improvement mostly reduces newly introduced errors on originally correct examples (33→12), rather than only increasing originally wrong examples corrected (4→6). This supports a retention interpretation for this endpoint, with the paired uncertainty and functional limits above.

![Function-dependent changes under matched recovery](figures/recovery-function-map.png)

The figure shows point differences from original Full, with Full128 adapted under the96-row parameter budget. Number near/far and far relation fail the original-Full chance-floor requirement and are marked. Positive changes there may describe learned functionality but cannot prove preservation of a reliable original capability. Completed answer-position replay and64 results are reported separately.

## Answer-position control confirms a repairable training loss

In the separately matched R0/R05 matrix, Full128 near-color accuracy is80.21% after R0, compared with92.71% for original Full:−12.50pp [−20.83,−4.69]. R05 raises it to100.00%. Native96 rises69.27→98.44%, retaining all178 originally correct load conditions instead of132. Family-clustered uncertainty and all positive/negative task comparisons are in [the recovery report](MEMORY_PRESERVING_RECOVERY.md). The new language checks show only small R05−R0 NLL changes, and the new QA bank remains separate. R0 has a different seed/initializer/context envelope from ordinary B, so this comparison establishes a repairable loss in this training protocol, not a clean estimate of a B-specific penalty relative to A. Ordinary replay is covered by prior work. It supplies a strong empirical control rather than a new compression algorithm.

## Exact primary1M checkpoints: independent function boundary

The same three checkpoints used in the640-cluster quality confirmation and90-process resource reproduction are now evaluated on the288-family recall bank. These are seed10101 primary artifacts, distinct from seed11101 replay controls.

| Checkpoint | Color near / far % | Number near / far % † | Relation near / far % |
|---|---:|---:|---:|
| Original Full128 | 92.708 / 70.312 | 25.521 / 25.000 | 68.229 / 35.938 |
| Primary Native96 | 76.562 / 69.792 | 25.521 / 35.938 | 66.667 / 37.500 |
| Matched BASS96 | 90.625 / 70.312 | 32.292 / 35.938 | 80.208 / 47.917 |
| Matched adapted Full128 | 76.562 / 77.604 | 32.812 / 40.104 | 85.417 / 44.792 |

† Both number endpoints and far relation fail original Full's corrected ability floor, as elsewhere in this bank. Primary Native96 and matched Full both lose16.146pp of near-color accuracy against original Full. Their adjusted intervals are[−26.738,−6.250] and[−26.563,−6.771]pp; both upper bounds lie below−5pp. Native−BASS near color is−14.063pp [−22.396,−6.771], and native−adapted Full near relation−18.750pp [−29.167,−9.896]. These are six-endpoint-adjusted per-contrast intervals.

This is a direct same-checkpoint counterexample to general memory replacement despite the confirmed scoped QA/resource point. It also establishes substantial forgetting in matched Full, beyond compression. The new262k seed11101 results are not a same-seed learning curve of these1M seed10101 models, so no budget-causality claim is inferred from their difference. [Exact primary memory aggregate](records/frozen-primary-memory-summary.json).
