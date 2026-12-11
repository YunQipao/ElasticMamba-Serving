# Memory-preserving recovery

The study compares language-only A, original natural-task B, and B with synthetic sequence replay P05/P10. The generator uses a training-only fact namespace. Final Phase11 recall uses another seed and9.9-million-range identifiers. The same total supervised positions, parameter range, teacher and optimizer apply within a rank.

Replay replaces128-token language rows with the final128 tokens of a memory sequence. These sequences include facts and answer continuation. At680 steps the corrected schedule uses263,243 positions in all arms, of which12,928/27,008 belong to replay sequences. The replay proportions are4.91% and10.26%; each replay sequence contains one final supervised query-answer token. These are101/211 answer positions plus the preceding sequence supervision. Answer-position scarcity remains an explicit limitation.

All variants retain ordinary language positions outside the P10 replay mask. They share the same padding envelope and teacher-forward count. Task input token counts differ by the memory history and are recorded. The first all-288-padding pilot was stopped after measured cost risk; partial records remain under the first package. New frozen source uses128 outside task/replay envelopes.

All frozen sequence-replay arms and the six rank96 answer-position arms are complete on inherited development QA, language/LAMBADA diagnostics and fresh recall families. The independent QA supplement is scored separately. Improvements shared by Full and compressed models are attributed to the training recipe.

## Replay coverage and interpretation

The inherited training bank uses paint colors{white,yellow,black,green}, room numbers{2,5,7,8}, and family relations{uncle,aunt,brother,sister}. The final historical-format bank shares2/4,1/4,2/4 answer words respectively, with different fact IDs, descriptors and questions. Calibration uses its own surface templates. This is a cross-format/value retention test, not exact-template memorization. The bank remains frozen after confirmation outcomes; a negative result cannot isolate representation capacity from incomplete replay-distribution coverage.

R0 Full96 reaches680 updates/263,243 supervised positions in about59 minutes under recorded contention. Its32k pilot allocated20.646GB at peak. Compare R05 to this exact microbatch-cost control, not to ordinary B's much smaller context budget.

## Frozen Full-first development gate

R0/R05 Full96 both complete680 updates. On the separate144-family calibration bank, their aggregate independent recall is87.153%/96.875% (+9.722pp). By domain, color is96.354%/98.438%, number96.875%/99.479%, and relation68.229%/92.708%. Inherited development QA is68.750%/70.000%. Both predeclared requirements are satisfied: at least+2pp recall and QA no worse than−5pp. The preplanned native/BASS96 and native/BASS/Full64 comparisons therefore proceed. These are development outcomes, not independent confirmation or evidence of a compression-specific algorithm.

Original Full on this calibration format scores90.625% color,83.333% number and60.417% relation (aggregate78.125%). R0 already improves on that baseline. Consequently, the R05 calibration gain is an increment in learned recall functionality; it is not by itself proof of reversing training-induced forgetting. The independent original-correct/error decomposition is required for that attribution.

## Recall task scope

The frozen generator queries the first record among4/12 facts. Sequential-gold histories add a reference-answer turn about the second record, whose answer differs from the target; that can remove a candidate without demonstrating arbitrary-query retention. Primary six-endpoint gates use independent requests only. Sequential results are secondary, with their actual lifecycle stated. The experiment does not claim randomized target position, free-running multi-turn equivalence or a fundamental state-capacity limit.

R0/R05 use the GHOST2-statistic initializer and seed11103, while the sequence-replay96 matrix uses the historical spectral initializer and seed11101. Compare replay with its own matched control. Cross-matrix differences combine initializer, data, seed and compute changes and do not identify an answer-supervision-only effect.

## Completed independent rank96 answer-position replay

All six arms complete680 updates,263,243 supervised positions and identical within-recipe schedules/cost envelopes. There are288 new fact families,96 per task. The following percentages average the two loads within each family; uncertainty is computed with families, not the192 load conditions, as units.

| Layout / recipe | Color near | Color far | Number near | Number far | Relation near | Relation far |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full128 / R0 |80.21|75.00|27.08|34.38|82.29|47.92|
| Full128 / R05 |100.00|91.67|29.69|61.98|100.00|79.69|
| Native96 / R0 |69.27|62.50|25.52|31.25|70.83|45.31|
| Native96 / R05 |98.44|86.46|27.08|50.52|95.83|84.90|
| BASS96 / R0 |91.67|67.19|25.52|35.42|79.17|50.00|
| BASS96 / R05 |100.00|77.08|30.21|63.54|98.44|74.48|

The frozen six-endpoint intervals give native near-color R05−R0+29.17pp [19.79,39.06], and Full+19.79pp [11.98,28.65]. Full was also impaired by the matched R0 training: near-color−12.50pp [−20.83,−4.69] against original Full. Thus ordinary functional replay repairs a training-related loss as well as improving compressed models. It is not a new state-specific objective.

Among the178 load conditions originally correct for Full, R0 Native retains132 and introduces46 errors; R05 Native retains all178, introduces none and additionally corrects11 cases. Full changes from150 retained/28 errors/4 new-correct to178/0/14. BASS changes169/9/7 to178/0/14. These are descriptive paired condition counts, with inferential resampling still clustered over96 families.

Recovery is function-dependent. Under R05, Native−BASS is+9.38pp [3.13,16.67] for far color and+10.42pp [4.17,17.71] for far relation, but−13.02pp [−20.83,−6.25] for far number. A post-hoc conservative sensitivity includes all102 named independent-request contrasts/interactions, with one million joint family bootstrap resamples (about245 per extreme tail). Its corresponding intervals are[1.04,19.27], [2.60,20.83] and[−23.44,−4.17]pp. This strengthens the descriptive tradeoff while preserving every original gate and per-contrast interval. It is not a newly preregistered algorithm-confirmation family. Original Full still fails the ability floor on both number endpoints and far relation; those are learned-function comparisons, not proof of preserving a reliable original capability.

Native near-color accuracy is close to R05 BASS/Full, but its paired lower bound is−5.21pp and narrowly misses the frozen−5pp margin. That uncertainty does not negate the large replay increment. Neither the lower bound nor any threshold is relaxed. The positive native-versus-Full replay interaction can reflect different starting deficits, ceiling effects and the selected-row adaptation parameterization. It does not identify an intrinsic compression-specific mechanism.

## Historical language and validation checks

| Layout / recipe | Viewed QA validation | LAMBADA correct /192 | Document-mean ΔNLL vs original Full |
| --- | ---: | ---: | ---: |
| Full128 / R0 |68.75%|108|+0.02634|
| Full128 / R05 |70.00%|109|+0.02529|
| Native96 / R0 |70.00%|103|+0.03538|
| Native96 / R05 |70.00%|103|+0.03458|
| BASS96 / R0 |66.25%|100|+0.00580|
| BASS96 / R05 |66.25%|101|+0.00503|

The language bank has23 source clusters; these are historical diagnostics. Native R05−R0 ΔNLL is−0.00080 [−0.00141,−0.00016], a small change rather than a material language improvement. Native R05 is worse than matched BASS in NLL by+0.02954 [0.01991,0.03960]. Its LAMBADA difference versus matched Full is−3.13pp [−7.81,1.56], so LAMBADA noninferiority remains unconfirmed. The new256-document QA and open-answer comparison remains separately pending.

## Decision scope

L1 functional learning is GO. L2 ordinary capability replay is GO as a strong recovery baseline. The independent function-specific effects are supported within the tested matched protocol, including a conservative multiplicity sensitivity, but do not establish a new compression algorithm or universal representation dominance. Full-wide B/C adaptation, other parameterizations and recovery-seed robustness have not been settled. These are separate262k GHOST2-initialized models; their memory gains are not spliced with the frozen primary1M model's latency to construct a Pareto claim.

The six optional rank64 answer-replay arms remain UNTESTED for budget allocation. The retained rank64 B/P10 million-position study tests a different, much sparser-answer recipe and cannot establish the upper limit of answer-position replay at64.

![Paired R05−R0 function recovery](figures/answer-replay-functions.png)

The figure uses the frozen six-endpoint correction separately for each model contrast, not the post-hoc102-comparison sensitivity. Near/far and capability-floor limits described above apply.

## Independent secondary QA supplement: sequence replay

On the independently compiled128-cluster/domain secondary bank, Native96 B ranks79.688%/59.375% (NQ/TriviaQA), while P10 ranks80.469%/58.594%; both macro averages are69.531%. BASS B and P10 both rank77.344%/58.594% (macro67.969%). Native B/P10 open EM is31.25%/40.625% with only32 documents/domain. Original Full is75.000%/44.531% in ranking and21.875%/9.375% open EM. The matched Full arms and all paired intervals remain in [the full numeric supplement](records/sequence-replay-qa-supplement.json). These point estimates do not establish general open-answer equivalence or superiority; they supply a frozen-checkpoint check alongside the memory gains. They are not the primary1M confirmation bank.

## Answer-position replay: completed independent QA and fixed curves

| Layout / recipe | NQ / TriviaQA ranking % | NQ / TriviaQA open EM % (32/domain) |
|---|---:|---:|
| full96 / R0 | 80.469 / 60.938 | 28.125 / 43.750 |
| full96 / R05 | 80.469 / 57.812 | 31.250 / 40.625 |
| native96 / R0 | 78.906 / 60.938 | 31.250 / 40.625 |
| native96 / R05 | 81.250 / 57.812 | 31.250 / 34.375 |
| bass96 / R0 | 78.125 / 59.375 | 31.250 / 37.500 |
| bass96 / R05 | 78.906 / 59.375 | 28.125 / 34.375 |

Native R05−R0 ranking is+2.344pp [0.000,+5.469] on NQ and−3.125pp [−7.031,0.000] on TriviaQA; macro−0.391pp [−2.734,+1.953]. Full's TriviaQA change is also−3.125pp [−7.031,0.000]. Relative to R05 BASS, native TriviaQA is−1.563pp [−7.813,+4.688], so the−5pp ranking noninferiority margin is not confirmed for the replay checkpoint. These intervals correct two domains within each named contrast, not all recipe comparisons. Native TriviaQA open EM changes40.625→34.375%, with only32 documents; this possible QA tradeoff is not suppressed by the stronger color-recall result. [QA supplement](records/answer-replay-qa-supplement.json).

At the fixed84/680 calibration checkpoints, average Full R0 recall is81.771→87.153%, while R05 is96.007→96.875%; original Full is78.125% in this distinct template bank. These calibration averages are not the independent288-family recall scores. Most R05 calibration recall gain appears early and the curve is close to a ceiling, providing no automatic trigger for1M/4M expansion. The full development QA and memory outputs are in [the fixed-curve aggregate](records/answer-replay-development-curves.json). Keep1M answer replay and64 answer replay UNTESTED rather than calling them failed.
