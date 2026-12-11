# Independent QA confirmation

The primary three checkpoints are fixed at Phase10's1,057,624 supervised positions. Each is evaluated on the new320-cluster NQ and320-cluster TriviaQA banks. Compilation excludes all available Phase9/10 clusters, query texts and observed text shingles. The source manifest and tokenizer hashes are in [the data receipt](receipts/confirmation-data.json).

The ranking diagnostic uses same-document, equal-token-length candidate foils and the mean log probability over complete answer tokens. Open greedy EM/F1 uses128 hashed documents per domain and is secondary. The four primary domain/reference comparisons use simultaneous intervals with alpha=.05/4, a −5pp margin and document-paired resampling. Macro and weakest-domain findings are both reported. New outcomes never select a checkpoint.

The inherited article compiler fixes the window before filtering for answer availability and caps it at208 tokenizer tokens. NQ history length is65/147.5/208 (min/median/max), and TriviaQA154/208/208. Complete candidate lengths are1–8 and1–6 tokens. The claim is therefore short-context, source-held-out ranking with constrained candidates. It does not establish long-context memory preservation or quality at every synthetic timing length.

A read-only execution-side audit finds zero article histories sharing any exact16- or32-token window with the five inherited language-training streams (680,198 tokens), in both the primary640 and secondary256 banks. [Audit receipt](receipts/language-overlap-audit.json). No samples or decisions are changed by this post-run check. It does not establish absence of pretraining contamination.

The public NQ release has no original article ID, URL or title field across12,836 records; all7,785 TriviaQA records supply document IDs. The frozen compiler therefore uses the prespecified normalized24-word prefix proxy and observed16-word shingle exclusions. Its320 units/domain are operational document/passage clusters. The post-hoc original-NQ metadata audit below identifies315 primary articles and retains separate article-level sensitivity; TriviaQA underlying-page independence remains unverified. Original paired intervals retain the frozen grouping. [Source schema audit](receipts/source-cluster-schema.json). No endpoint, sample or cluster algorithm is changed after observing outcomes.

All three primary checkpoints are complete. The first table below reports the native/BASS comparison, followed by the adapted-Full result.

## Verified first matched comparison

The complete native/BASS comparison uses320 frozen operational passage/document clusters per domain. Native NQ/TriviaQA ranking is80.625%/55.938%, while BASS is81.250%/56.875%. Differences are−0.625pp [−3.750,+2.500] and−0.938pp [−4.062,+2.188], with the frozen four-comparison correction. Both native-versus-BASS domain lower bounds exceed−5pp. Macro difference is−0.781pp [−2.969,+1.406].

Observed paired discordance is5.00% and4.6875%. At a true difference of zero, the plug-in80%-power planning counts are223 and209 documents per domain. At a true−2pp difference they rise to620 and580. These estimates describe the planning sensitivity, while the primary decision uses the actual confidence bounds.

Secondary open EM differences are−1.562pp [−7.812,+4.688] for NQ and+0.781pp [−3.906,+5.469] for TriviaQA. NQ open EM does not meet a−5pp noninferiority claim at this secondary sample size. The adapted-Full result is reported below.

## Completed three-arm primary result

| Checkpoint | NQ ranking % | TriviaQA ranking % | Macro ranking % | NQ open EM % | TriviaQA open EM % |
|---|---:|---:|---:|---:|---:|
| Native96 |80.625|55.938|68.281|18.750|36.719|
| Matched BASS96 |81.250|56.875|69.063|20.313|35.938|
| Matched adapted Full128 |81.875|58.438|70.156|17.969|39.844|

Native versus adapted Full ranking differences are−1.250pp [−4.688,+2.188] for NQ and−2.500pp [−5.625,+0.625] for TriviaQA. The latter does not pass the frozen−5pp bound. Macro difference−1.875pp [−4.219,+0.469] cannot override the weakest-domain endpoint. Three of the four predeclared domain/reference comparisons pass. The fourth is inconclusive for noninferiority, not proof of a true loss exceeding5pp.

The formal supported quality claim is the native96 comparison against equally trained BASS96 on complete-answer ranking. Full quality equivalence is unconfirmed. Native versus Full secondary open EM differences are+0.781pp [−3.906,+5.469] and−3.125pp [−7.812,+0.781]. No per-domain general open-answer equivalence is claimed.

![Simultaneous document-paired ranking intervals](figures/independent-qa.png)

The figure uses the four predeclared domain/reference comparisons. Green intervals pass the ranking noninferiority margin; the orange interval remains inconclusive. It does not depict open-answer equivalence.

## Article-use controls

Native96 ranking gains from the correct article versus no article are23.125pp on NQ and15.625pp on TriviaQA; versus an unrelated article they are27.500pp and14.375pp. Thus the model uses passage information, while its no-article accuracy remains57.500%/40.313%, well above four-way chance. Candidate and question priors remain substantial. These controls prevent attributing all ranking accuracy to stored article information. Counterfactual-edited contexts remain a separate secondary diagnostic, not a general memory-equivalence criterion.

| Model / source | Correct passage % | No passage % | Other passage % | Joint original/edited success |
|---|---:|---:|---:|---:|
| Native96 / NQ |80.625|57.500|53.125|95/314|
| BASS96 / NQ |81.250|59.375|53.750|86/314|
| Adapted Full128 / NQ |81.875|57.813|56.250|93/314|
| Native96 / TriviaQA |55.938|40.313|41.563|85/318|
| BASS96 / TriviaQA |56.875|39.688|43.125|85/318|
| Adapted Full128 / TriviaQA |58.438|40.313|43.125|90/318|

The condition named`unrelated` uses a different operational document cluster, matched length and no correct-answer aliases; semantic irrelevance or a distinct underlying Wikipedia article is not guaranteed. The edited-success count requires both the original and swapped-history ranking to be correct. Swaps are synthetic literal edits, and only314/318 source examples admit the construction. These secondary controls are not official QA scores or evidence of between-model counterfactual superiority.

Native's correct-minus-none95% paired intervals are[17.188,29.063]pp on NQ and[10.938,20.313]pp on TriviaQA. Correct-minus-other intervals are[21.250,33.750]pp and[9.375,19.375]pp. These describe within-model context contribution under the chosen controls; they do not show that all accuracy comes from history or certify general memory preservation.

## Predefined GHOST2-initialization reference

The separately frozen ordinary1M GHOST2-initialized native96 baseline scores83.125%/57.500% on NQ/TriviaQA (macro70.313%), with open EM14.844%/37.500%. Its ranking differences versus adapted Full are+1.250pp[−1.875,+4.480] and−0.938pp[−3.750,+1.875] in a secondary six-contrast family across the three primary references and two domains. These support scoped ranking noninferiority as secondary corroboration; they do not replace the four primary tests. Its macro difference versus the historical-spectrum native initializer is+2.031pp[−0.365,+4.531], so superiority of initialization is not established.

The GHOST2 implementation is a mechanism adaptation with the previously verified author-statistic parity check; it is not a full reproduction of the authors' calibration/data/training settings. Predicted-token budgets match, while the new teacher-padding envelope and measured contention costs are separately reported. In fresh synthetic recall this checkpoint still loses near-color retention relative to original Full, and the Full fails the chance-floor check on both number endpoints and far relation. Thus ranking improvement does not imply general-memory equivalence.

For native versus adapted Full, observed discordance is5.625%/5.000%. The corresponding80%-power planning counts are251/221 documents at true difference0, and696/612 at true−2pp. The actual fixed320/domain comparison remains final; these sensitivity estimates do not authorize extending the confirmation until it passes.

## Secondary article-benefit comparison

The native-minus-BASS difference in correct-versus-absent article benefit is+1.25pp [−2.50,+5.00] on NQ and−1.56pp [−4.38,+1.25] on TriviaQA. This does not establish a representation-specific advantage in context use. Native and adapted Full have identical40.31% no-article TriviaQA accuracy, while native correct-article accuracy is2.50pp lower; their article-benefit interaction is−2.50pp [−5.31,0.00]. These are secondary paired control contrasts (four-comparison correction within this metric, not correction across every control outcome). Removing an article also changes the input trajectory, so the interaction is not an isolated causal estimate of stored-state capacity.

## Post-hoc original-article provenance sensitivity

A bounded public-metadata join recovers original NQ Wikipedia titles/URLs from the pinned validation release. All320 primary questions map, yielding315 articles (at most two questions per article). Seven articles overlap prior evaluation and four overlap explicit SQuAD QA training; their union contains10 articles/10 current questions. The sensitivity excluding all identified overlapping articles therefore contains310 questions from305 articles. One of352 prior NQ cases lacks a metadata match; unknown/redirected overlap is not ruled out. All338 explicit SQuAD training clusters were matched to the official training titles. This corrects the operational interpretation above without changing the frozen result. [Metadata audit](receipts/article-source-audit.json).

All315 articles: native-minus-BASS96 ranking difference-0.635pp [-3.810,+2.540], equal-article paired bootstrap (100,000 draws, alpha=.05/4).

The305 source-excluded articles: native-minus-BASS96 ranking difference-0.656pp [-3.934,+2.623], equal-article paired bootstrap (100,000 draws, alpha=.05/4).

All315 articles: native-minus-adapted Full128 ranking difference-1.270pp [-4.762,+1.905], equal-article paired bootstrap (100,000 draws, alpha=.05/4).

The305 source-excluded articles: native-minus-adapted Full128 ranking difference-0.984pp [-4.262,+2.295], equal-article paired bootstrap (100,000 draws, alpha=.05/4).

These estimates average question differences within each article and then give articles equal weight, so their estimand differs slightly from the frozen passage-cluster mean. They are post-hoc sensitivity analyses, not a new preregistered test, a replacement sample or permission to promote an unsuccessful endpoint. They do not resolve Wikipedia redirects or establish absence of pretraining contamination. TriviaQA retains operational document IDs; its multi-snippet source format does not certify independence of every underlying web page. The original four-test result and inconclusive Full TriviaQA endpoint remain unchanged.

## Pretrained Full reference, separately frozen

Original Full128 scores75.938%/37.500% in complete-answer ranking and9.375%/22.656% open EM on the same primary bank. Its macro ranking is56.719%, below all three adapted primary arms. This reference is descriptive and does not change the predeclared four comparisons. Training-associated QA gains therefore coexist with the matched Full's independently measured near-color loss; neither effect is assigned exclusively to compression.

## Exact-checkpoint historical language diagnostics

This is the inherited64-segment/23-source-cluster language bank and192-document LAMBADA diagnostic, not a newly blind language confirmation. The six contrasts below (three primary arms by two endpoints) use alpha=.05/6.

| Primary checkpoint | Language ΔNLL vs original Full | LAMBADA correct/192 | LAMBADA difference pp |
|---|---:|---:|---:|
| Native96 | +0.01621 [-0.00199,+0.03572] | 109 | +0.000 [-5.208,+5.208] |
| Matched BASS96 | +0.00752 [-0.00466,+0.02113] | 104 | -2.604 [-7.292,+1.562] |
| Matched adapted Full128 | +0.00361 [-0.00772,+0.01699] | 107 | -1.042 [-5.729,+3.125] |

Original Full is109/192. Native has the same LAMBADA point accuracy, but its lower bound−5.208pp narrowly misses the−5pp criterion; do not relax the gate or call a zero point difference proof of noninferiority. Language ΔNLL is small in this bank, while the independent primary color-recall loss is a separate observed functional failure. [Historical aggregate](records/primary-historical-language-summary.json).
