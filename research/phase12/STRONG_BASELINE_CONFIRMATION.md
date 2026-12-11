# Strong-baseline and second-seed confirmation

## Frozen comparison

The primary historical seed is10101. Independently repeat the2732-update B recovery with seed12101, retaining final endpoints without confirmation-based selection. Native96 and selected-row BASS96/matched Full128 train the same96 B/C-coordinate rows, causal-convolution weights and biases (9,483,264 scalars). The stronger BASS96 exposes all128 original B/C rows; wider Full128 is a separate scope control. Their12,644,352-parameter adaptation range and costs are reported rather than described as equal-parameter replications.

All five new arms share the same seeded task schedule, frozen pretrainedFull teacher, CE/KD weights.75/.25, AdamW1e-4 and clipping1. State96 is physical in native/BASS; matchedFull's96 suffix describes its adaptation range, not a96-dimensional recurrent cache. BASS retains128 pre-SiLU/Conv channels and maps state after the nonlinearity; native physically removes channels. This is not a proof that dense rotation can be absorbed through Conv/SiLU, nor identical function classes.

## Cost and uncertainty rules

Verify schedule digests, actual inputs, predicted targets, padded teacher positions, teacher forwards, parameter counts, teacher section time, total training process wall and peak. Equal inputs/teacher calls do not make wider student backpropagation identical compute. Save native-process-wall-budget prefixes as a secondary diagnostic, with changing contention explicitly attached. They do not establish a controlled exclusive-GPU-time experiment. A budget-matched claim requires the measured resource itself to match; otherwise mark that stronger interpretation UNTESTED.

Use the sole admitted9313…640-article cohort and alpha=.05/12 article-paired100,000-resample ranking family. Report both seeds separately, each source, weakest source and original-correct retention. Do not treat the second seed as640 more independent articles. Stronger historical all-row BASS has not been trained and remains UNTESTED. Open EM/F1 are secondary, separately intervalled; no open equivalence follows from rank noninferiority.

## Results

All five second-seed2732-update training arms have completed with the same schedule digest and target/input/teacher envelope. See`records/second-seed-training-costs.json` and`figures/second-seed-training-cost.png`. Native/selectedBASS/matchedFull adapt9,483,264 parameters; all-row BASS/widerFull adapt12,644,352. Each has1,057,624 targets,1,499,896 actual input positions,1,835,904 padded teacher positions and2,732 teacher forwards. Observed process wall is25.8/48.6/44.1/48.8/34.6 minutes, respectively, under changing contention; this is not an exclusive-GPU compute comparison.

The admitted article scores are now received for every96-dimensional primary arm. The following are frozen native-minus-reference complete-answer ranking differences in percentage points, with alpha=.05/12 paired article intervals (100,000 draws). Every row uses320 independent articles/domain; training seeds share these articles.

| Seed | Reference | NQ difference [interval] | Wikipedia difference [interval] | Both domains meet−5pp? |
|---|---|---|---|---|
|10101|bass96|-0.625 [-4.375,+3.125]|-1.875 [-5.625,+1.562]|not confirmed|
|10101|full96|-0.625 [-5.000,+3.750]|+0.000 [-2.812,+2.812]|yes|
|12101|bass96|-1.250 [-5.938,+3.438]|+0.312 [-3.438,+4.062]|not confirmed|
|12101|full96|-1.250 [-5.625,+3.125]|-0.938 [-4.688,+2.812]|not confirmed|
|12101|bass96e128|-1.875 [-6.250,+2.188]|-0.312 [-4.062,+3.438]|not confirmed|

The point deficits remain modest, but the prespecified simultaneous domain-level requirement is not met for either seed versus selected-row BASS, or the new seed versus the all128-row BASS upper bound. This is inconclusive noninferiority, not proof that native is worse by more than5pp. The macro average does not replace the frozen domain requirement, and the historical Phase11 result is unchanged. The historical seed versus matchedFull passes both domains; the second seed versus matchedFull does not. No extra articles, checkpoint changes or wider margins are introduced after seeing the outcomes.

Strict equal-exclusive-compute benefit remains UNTESTED. Prospective native-process-wall prefixes are evaluated only on development; changing contention prevents their interpretation as a controlled equal-GPU-compute experiment. The completed resource results are reported below and in the exact-checkpoint resource tables.

## Rotated implementation scope

“BASS” here names the inherited BASS-inspired orthogonal balanced-subspace adaptation, not a complete official BASS/SPAR reproduction. The2,048-token calibration computes delta-weighted B/write and C/read Gramians, takesSVD(LoᵀLc), thenQ=QR(LcV), and projects both writes/reads with its orthonormal prefix. This orthonormal-prefix mechanism agrees with publishedBASS§5.2; calibration uses2,048 tokens rather than the published4,096, and local recovery/runtime adaptation is not a full-author reproduction. See`receipts/rotated-baseline-mechanism.json`. All128-row recovery strengthens this fixed implementation; broader state-of-the-art or full-author-reproduction claims remain unsupported. No basis or experiment is changed by this source clarification.

## Separate open-generation endpoint

Open EM has its own intervals and gives a different result from ranking. Native−BASS open-EM intervals at alpha=.05/12 are: seed1 NQ+0.938pp[−3.750,+5.625], Wikipedia+3.750[−0.938,+8.750]; seed2 NQ+1.562[−2.500,+5.938], Wikipedia+4.062[−0.312,+8.438]. Against all128-row BASS, seed2 is+2.188[−1.875,+6.562] and+4.375[−0.312,+9.062]. All six satisfy the separate−5pp open-EM bound. These are secondary, pre-existing open endpoints, not a replacement for failed/inconclusive primary ranking requirements. Native versus matchedFull NQ open-EM remains inconclusive in both seeds.

The all-row BASS open-EM macro difference is+3.281pp[+0.156,+6.562] under the separately reported conservative interval. Treat this as a secondary macro signal: it is one stronger-baseline seed on shared articles, not a confirmed new recovery algorithm or a promotion of macro to the primary hypothesis. Low absolute open scores and twelve-token local-generation rules remain visible.

## Final resource and compute interpretation

All64 new resource processes pass, including48 principal processes. The exact seed12101 native96 versus all128-rowBASS96 batch16 Graph request reductions are10.398% and5.786%, positive in all three rounds, at128/128 and512/64. Against the faster validFull backend they are2.457% and3.912%, below the5% practical gate. Resource acceptance does not rescue the inconclusive primary ranking contrasts. Selected96/all128-rowBASS openEM comparisons retain their separate quality interpretation.

Prospectively saved process-wall-budget prefixes have completed independent development evaluation, with no new training. Equal target/input/teacher counters and prefix time envelopes are documented; changing contention prevents a strict equal-exclusive-GPU-compute advantage claim. Wider BASS remains an explicitly larger parameter range, not an equal-parameter arm. Cold/lifecycle penalties are retained in[resource tables](PERFORMANCE_CONFIRMATION.md).
