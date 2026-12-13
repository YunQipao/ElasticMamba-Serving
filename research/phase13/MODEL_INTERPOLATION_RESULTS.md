# Same-coordinate model interpolation results

**L1 GO; L3 joint-function advantage not established; stop this selected interpolation recipe.** The frozen alpha=.75 does not resolve the QA/memory tradeoff and does not dominate the pureBAL endpoint. No new alpha is chosen from confirmation.

## Endpoints and development-only choice

Use correctedPhase12 native96 R0/BAL seed12107 final680, identical GHOST2 mapping/base/9,483,264 adapted B/C+Conv/bias parameters. Complete endpointSHA and common-position counters are in`receipts/interpolation-endpoint-compatibility.json`. Mixing changes only those compatible parameter values; it never combines ranks, native/BASS coordinates or online outputs.

Five-alpha development uses32 fresh articles/source and96 fresh fact families. QA is71.875%/71.875% for every alpha; memory macro increases37.500→40.625→46.354→52.083→59.896%. The predeclared eligible-interior rule freezes.75; alpha1 is already best in development memory. This is a representative tradeoff test, not evidence of interior superiority. The selection record predates all new confirmation outcomes.

## Independent confirmation

The same selected endpoint and both boundary endpoints use128 independent new articles/source and768 fact families (256/task, paired near/far), distinct from development/training and all Phase12 articles. No sample extension or final-checkpoint selection occurs. Both natural sources remainWikipedia.

| Endpoint | NQ rank % | Wiki rank % | NQ EM % | Wiki EM % | Memory macro % |
|---|---:|---:|---:|---:|---:|
|original|71.094|80.469|6.250|18.750|42.513|
|a000|78.906|78.906|15.625|35.938|43.945|
|a075|75.781|78.906|13.281|36.719|53.320|
|a100|75.781|78.125|14.062|36.719|60.938|

Macros describe all six endpoint points; they do not replace per-task or per-domain gates. OpenF1 and continuationNLL remain separately reported in`records/supplementary-confirmation.json`.

| Contrast | Endpoint | Difference pp [simultaneous interval] |
|---|---|---|
|a075__minus__a000|naturalquestions|-3.125 [-8.594,+0.000]|
|a075__minus__a000|triviaqa|+0.000 [+0.000,+0.000]|
|a075__minus__a000|color:near|+6.250 [-1.172,+13.672]|
|a075__minus__a000|color:far|+9.766 [+2.734,+17.188]|
|a075__minus__a000|number:near|+7.812 [+1.172,+14.844]|
|a075__minus__a000|number:far|+5.859 [+1.172,+10.938]|
|a075__minus__a000|relation:near|+14.844 [+7.812,+22.266]|
|a075__minus__a000|relation:far|+11.719 [+5.469,+18.750]|
|a075__minus__a100|naturalquestions|+0.000 [-4.688,+4.688]|
|a075__minus__a100|triviaqa|+0.781 [+0.000,+3.906]|
|a075__minus__a100|color:near|-7.031 [-12.109,-2.734]|
|a075__minus__a100|color:far|-5.469 [-10.156,-1.953]|
|a075__minus__a100|number:near|-4.688 [-10.547,+0.781]|
|a075__minus__a100|number:far|-10.547 [-17.188,-4.297]|
|a075__minus__a100|relation:near|-6.641 [-12.500,-1.562]|
|a075__minus__a100|relation:far|-11.328 [-18.359,-5.078]|

These sixteen main contrasts usealpha=.05/16,100,000 paired article/family bootstrap draws. Near/far reuse families and are not additional independent samples. The.75−R0 NQ effect−3.125pp[−8.594,0] fails to confirm the frozen−5pp retention condition, while five of six memory intervals are positive. VersusBAL, all six memory points fall and five intervals exclude zero; there is no NQ ranking point improvement. Far-relation loss versusBAL even has its upper bound below−5pp. The result is neither generalFull equivalence nor a successful joint-function remedy.

A zero-width Wiki empirical interval reflects no observed discordance, not proof of exact population equality. New natural control points and low absolute generation scores constrain interpretation. Functional answer vocabulary is limited and the new synthetic suite alone does not isolate queried-history use from task priors. No standalone interpolation/memory algorithm paper is justified.

## Single-model and numerical proof

All five development mixtures and final confirmation endpoints pass unchanged merged/unmerged Prefill/Decode logit and everyConv/SSM FP32 allclose(.002,.0002) ANDrelativeL2≤2e−5 checks. A separate process drops the builder and teacher, verifies both weak references are dead, then repeats inference with one merged model. Selected checkpointSHA is`1a85b4b70bfd0a81e1ec06688cfabe2b8045b13a8b96a4b40fb3506f081503d6`. Runtime adaptation parameters and online-basis bytes are bothzero; unique model-weight storage is1460742144B.

The standalone reference cache holds1,290,240B convolution history plus37,748,736B SSM state. It keeps three past Conv positions, whereas the formally timedPacked/SSU backend keeps a four-slot window. This is a single-model implementation proof, not a newPacked/Graph byte or latency comparison. No Phase12 speed is attached to this new checkpoint. Full loading/validation parents can exist temporarily before release; minimal whole-lifecycle memory is not claimed.

## Stop decision

No further blend ratio, rank, loss or1M expansion follows these confirmation outcomes. Alpha.25/.5 independent confirmation, newPacked/Graph timing and generalFull-replacement tests remainUNTESTED. Standard parameter interpolation is retained as a useful negative auxiliary baseline; MainA stays closed and ready on its limited empirical framing.

The six synthetic functional accuracies use four-candidate complete-answer mean-token-log-probability ranking, not free-generation recall. Natural QA open EM/F1 is evaluated separately. No new synthetic no-history/unrelated-history model control is collected, so accuracy alone does not isolate historical information use.
