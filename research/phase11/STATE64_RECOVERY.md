# State64 recovery

The bounded matrix compares the historical spectral-coordinate initializer, the sequential GHOST2 mechanism adaptation, BASS64 and a same-parameter adapted Full128. Every layout retains the full heads, D skip, residual and internal compute width. The Phase10 GHOST2 statistic parity receipt is inherited; the calibration corpus and reference implementation remain mechanism-level adaptations.

Ordinary B and P10 are evaluated at 262k. A 1M extension is reserved for the new GHOST2 coordinate model, the replay candidate and their matched BASS/Full controls. Promotion uses the predeclared development gate in [the protocol](PROTOCOL.md). The Phase11 QA confirmation set does not participate in promotion.

The conditional 1M execution starts at initialization and replays the same fixed-seed schedule because the 680-step artifacts do not contain resumable AdamW state. This preserves the full optimizer trajectory. Final-checkpoint supervision is 1,057,624 positions, while campaign cost separately includes the263,243-position screen. Do not count the intermediate 680 metadata of the 1M run as another separate experiment or hide the earlier screening cost.

## Completed 262k screening

All arms below use seed 11101 and 263,243 supervised positions. The entries are percentages on the new 288-family memory bank, averaged over the two fact loads within each family. There are 96 independent families per task. The Full row retains state128 but uses the matched rank64 trainable-parameter budget.

| Initialization / layout | Recipe | Color near / far | Relation near / far |
| --- | --- | --- | --- |
| Original Full128 | None | 92.71 / 70.31 | 68.23 / 35.94 |
| Spectral native64 | B | 61.46 / 42.71 | 42.71 / 30.73 |
| Spectral native64 | P10 | 78.13 / 49.48 | 53.65 / 32.81 |
| BASS64 | B | 82.81 / 60.42 | 75.52 / 35.94 |
| BASS64 | P10 | 96.35 / 67.19 | 84.38 / 42.71 |
| Matched Full128 | B | 85.94 / 76.04 | 85.42 / 45.31 |
| Matched Full128 | P10 | 93.23 / 85.42 | 88.02 / 53.13 |
| GHOST2-statistic native64 | B | 44.79 / 48.44 | 45.31 / 42.19 |
| GHOST2-statistic native64 | P10 | 69.79 / 64.58 | 66.67 / 49.48 |

P10 improves spectral-native near color by +16.67pp [8.85,25.00] and near relation by +10.94pp [4.17,18.23]. GHOST2-statistic native improves by +25.00pp [15.63,34.38] and +21.35pp [13.02,30.21]. These are six-independent-endpoint-adjusted intervals within each replay-versus-B contrast, not an across-initializer superiority test. GHOST2 does not uniformly dominate the spectral initializer.

Spectral native64 P10 remains below matched BASS64 on near color by −18.23pp [−28.13,−9.38] and far color by −17.71pp [−27.60,−8.68]. Thus meaningful retention recovery coexists with a substantial remaining representation/recipe gap. The Full ability floor fails both number endpoints and far relation in this bank; those cannot support general preservation claims.

Development QA averages are 65.00/66.25% for spectral-native B/P10, 65.00/66.25% for BASS, 67.50/67.50% for matched Full, and 62.50/63.75% for GHOST2-native. These viewed development values are not the independent QA confirmation. The already frozen 1M promotion uses only the specified historical development recall and QA gate, not this new memory bank.

Historical language diagnostics give spectral-native B/P10 ΔNLL of +0.05188/+0.05381 against original Full, and GHOST2-native +0.03368/+0.03309. The corresponding GHOST2 P10 interval is [0.02067,0.04592]. Their LAMBADA deficits are −10.42/−9.90pp and −7.81/−7.81pp respectively. These are historical diagnostics, with the document-paired interval scope retained in the numeric record, not proof of broad deployment equivalence.

## Remaining fixed comparisons

The six conditional1M GHOST2/BASS/Full runs completed under the frozen gate. The six-arm rank64 answer-position R0/R05 supplement remains UNTESTED under the explicit budget boundary; the rank96 supplement completes separately. This does not cancel the matched rank64 B/P10 1M comparison. No State64 same-quality runtime claim will be assembled from a different checkpoint or the historical State64 speed result. A skipped or unfinished endpoint remains UNTESTED rather than a failed algorithm.

The ordinary and P10 GHOST2-native64 restarts reproduce the independent screening prefix exactly at680 steps: checkpoint SHA256, schedule SHA256 and all supervision counters are identical. See [the parity receipt](receipts/restarted-prefix-parity.json). This supports the same-prefix interpretation of the1M extension while preserving both runs in campaign cost.

## Completed1M matched recovery

All six trajectories reach1,057,624 supervised positions at seed11101. Native uses the GHOST2-statistic coordinate initializer. B/P10 share the same final token budget and retain the respective ordinary/replay schedules; matched BASS64 and Full128 use the rank64 trainable-row budget. The288-family bank remains separate from promotion data. These are exploratory1M function comparisons, not a replacement for the originally frozen16-contrast State64 ranking family.

| Layout | Recipe | Color near / far % | Number near / far % | Relation near / far % | Historical QA % | LAMBADA correct/192 | Language ΔNLL |
|---|---|---:|---:|---:|---:|---:|---:|
| native64 | B | 50.00 / 61.46 | 26.04 / 30.73 | 48.44 / 47.92 | 70.00 | 101 | +0.04067 |
| native64 | P10 | 88.54 / 82.81 | 39.06 / 45.83 | 71.35 / 48.44 | 68.75 | 99 | +0.04281 |
| bass64 | B | 58.33 / 55.21 | 25.52 / 29.69 | 58.33 / 38.02 | 68.75 | 92 | +0.03058 |
| bass64 | P10 | 82.29 / 71.35 | 31.25 / 48.44 | 78.12 / 45.83 | 68.75 | 88 | +0.02961 |
| full64 | B | 65.62 / 68.23 | 26.56 / 34.90 | 78.65 / 48.44 | 73.75 | 108 | +0.01323 |
| full64 | P10 | 81.25 / 78.65 | 60.42 / 55.73 | 94.79 / 69.27 | 71.25 | 107 | +0.01515 |

Native P10−B near-color improvement is+38.54pp [27.60,48.96], with far-color+21.35pp [11.98,31.25]. Compared with matched P10 BASS64, native is+6.25pp [−1.56,14.58] on near color and+11.46pp [3.13,20.31] on far color; near relation is−6.77pp [−15.28,1.56] and far relation+2.60pp [−6.95,12.50]. These use the six-endpoint correction within each named contrast, not a global post-hoc superiority claim.

Native B/P10 language ΔNLL intervals against original Full are[0.02420,0.05700]/[0.02549,0.06033]. BASS intervals are[0.01304,0.04759]/[0.01121,0.04741], and matched Full[0.00234,0.02418]/[0.00341,0.02695]. These historical23-source-cluster diagnostics support bounded language recovery but do not establish every memory or LAMBADA gate. Native P10 LAMBADA99/192 remains below original Full109/192.

The physical architecture yields48.49% lower FP32 active Conv+SSM cache than Full. Formal speed of these newly trained64 checkpoints is UNTESTED; historical64 speed is not attached to their quality. The completed independent256-question QA supplement is reported below without model selection. The6-arm64 answer-position R0/R05 extension remains UNTESTED for budget, so its successful96 recipe cannot be assumed to have failed at64.

L1 physical feasibility: GO. L2 bounded functional recovery: GO. L3 general matched-resource advantage: NOT CONFIRMED. L4 general replacement: NO-GO for the tested recipes. Stop further automatic budget expansion; retain64 as a recoverable but function-dependent low-capacity boundary.

## Completed independent secondary QA supplement

|1M checkpoint | NQ / TriviaQA ranking % | Macro % | NQ / TriviaQA open EM % |
|---|---:|---:|---:|
| B native64 | 79.688 / 64.062 | 71.875 | 18.750 / 25.000 |
| B bass64 | 77.344 / 59.375 | 68.359 | 21.875 / 21.875 |
| B full64 | 82.812 / 58.594 | 70.703 | 25.000 / 28.125 |
| P10 native64 | 80.469 / 61.719 | 71.094 | 18.750 / 25.000 |
| P10 bass64 | 78.125 / 59.375 | 68.750 | 18.750 / 21.875 |
| P10 full64 | 83.594 / 58.594 | 71.094 | 28.125 / 25.000 |

The new bank uses128 operational clusters/domain and open32/domain. Native B−BASS ranking differences are+2.344pp [−2.354,+7.813] and+4.688pp [−0.781,+10.156]; macro+3.516pp [−0.391,+7.422]. P10 differences are+2.344pp in both domains, with intervals[−3.906,+8.594] and[−3.125,+8.594]. These secondary intervals adjust two domains per named comparison, not the entire recipe/model search. They support recoverable scoped quality but do not establish native superiority. The matched-Full NQ lower bound is−9.375pp for both recipes, leaving that noninferiority claim unconfirmed.

The originally frozen16-contrast State64 family concerns the262k spectral and optional answer-position arms: both measured spectral comparisons are NOT_CONFIRMED, and both unrun answer recipes remain UNTESTED. Do not replace them with the more favorable1M initializer outcome. The new1M quality results and actual FP32 architecture bytes justify L2 follow-up value, while same-checkpoint CUDA/Graph/speed at64 remains UNTESTED. Neither that missing resource check nor the unrun64 answer replay is labeled an algorithm failure. [All secondary aggregates](records/state64-qa-supplement.json).
