# Performance reproduction

The main grid uses the exact frozen rank96 native/BASS/adapted-Full checkpoints, the quality-file SHA and checkpoint SHA in each timing output, request lengths128/128 and512/64, batches1/16/32, and at least three interleaved independent processes per condition. Preserve Eager and Graph, TTFT/TPOT, unique weights, basis, active Conv+SSM, graph allocator delta and process peak separately.

Training and quality evaluation may coexist when free memory exceeds measured peak plus a3GiB margin. Formal timing waits for an uncontended measurement window. Phase11 removes the earlier blanket rule blocking training when any GPU context exists. Shared-card training utilization and observed memory are recorded separately from process elapsed time.

A bounded read-only check found RTX4090 and A40 hardware at the backup host, with multiple active allocations and limited free memory. A second-GPU formal checkpoint comparison is presently unconfirmed. Access to a server alone does not authorize transfer of previously restricted private archives. No hardware-generalization claim follows from the A100 result.

The90-process primary grid is complete; its full table follows below. The separately reported compatibility port and cache-reservation follow-ups are complete. Historical BF16 and Nsight HBM/L2 remain BLOCKED. Pause-state INT8 and active low-rank recurrence retain different lifecycle accounting.

A same-card correctness-only pilot exits with actual CUDA OOM at short-Prefill Triton autotuning before the document probe. Six shared-device samples around that window range20,439–34,460MiB used; these are not attributable process peaks and do not reveal the failed allocation size. The pilot supplies no numerical result or usable timing. Its process exits and existing work continues. The identical numerical executor subsequently completes the primary uncontended matrix below; quality/reference tasks remain independent of that gate.

## Official370M W8A8 lifecycle probe

The fixed official checkpoint loads in the existing isolatedTorch2.4/CUDA12.1 runtime and produces finite cached Prefill and eight Decode steps. Unique weights total421,342,824B. Actual eager Conv is442,368B INT8 and active SSM is25,165,824B FP16, unchanged after Decode. The Graph allocation API returns an INT8 SSM of12,582,912B; that allocation alone is not a completed Graph execution. Its secondary QA evaluation is complete. It is an unmatched pretrained quantized Full reference, not one of the equally trained primary arms. The public model revision and transfer/load hashes are recorded in the download receipt. Only the newly downloaded Mac transit weight was removed after hash and load verification.

## Quantized evaluation interface correction

The first language-only probe passed a strided`ids[:,:-1]` tensor to the official embedding kernel. A bounded15-token test changed10 token embeddings between strided and contiguous input (max absolute difference0.961914); contiguous input exactly matched indexed dequantization. The first language NLL is therefore an invalid interface result and cannot establish quantization quality loss. Positioned QA and LAMBADA already construct contiguous tensors, so their results remain valid. The wrapper now explicitly materializes contiguous token input; a separate language-only job retains the corrected result without overwriting the first run. No official weights or kernels are modified.

The official W8A8 checkpoint scores71.563%/38.125% on the new NQ/TriviaQA ranking diagnostic, with open EM10.156%/22.656%. Its macro ranking is54.844%,13.438pp below the trained primary native96 (secondary simultaneous interval[−17.813,−9.063]pp). This comparison is unmatched for task recovery, so the gap is not attributed entirely to quantization. It does not support a same-quality speed claim.

The corrected contiguous-input language probe completes normally. Across64 historical language segments from23 source clusters, mean segment NLL is2.95090 (token-weighted2.94974; equal-source-cluster mean2.92682). These denominators differ and are explicitly retained. The first strided-input NLL8.9557 is invalid. Corrected LAMBADA and the originally valid positioned QA are kept with their own endpoint scope; none establishes matched-training quantization superiority or inferiority.

## Measurement scope

Graph requests consist of Eager Prefill plus Graph Decode. `cold_request_ms` is the first timed shape after validation, rather than end-to-end process startup and model loading. Physical CUDA cache accounting uses four Conv positions; the FP32 reference implementation stores three previous inputs. Reference-cache bytes are not substituted for CUDA allocations. Lifetime allocator peaks include model validation and capture; timed peaks and reserved memory are reported separately. Sampled driver peaks are lower bounds, and allocator deltas do not identify exact kernel workspace or HBM traffic.

The fixed-length execution probes use seeded random, teacher-forced token IDs shared across layouts within a round. They execute the real Prefill/Decode kernels but exclude token generation policy, tokenization, networking and scheduling. Their latency is not the end-to-end latency of an official QA service.

## Rejected legacy interpreter-path repeat

All nine same-binary interpreter-path attempts reject the original FP32 gate before timing. Native96 first short-Prefill logits have max absolute error0.05532 and relativeL2 8.60e−4 despite Top1 agreement1.0; both values fail the unchanged acceptance checks. These records provide no accepted request timings. The legacy runner omitted explicit Triton default precision, whereas the final already frozen executor sets `TRITON_F32_DEFAULT=ieee`. The final physical/log-probability/Graph gates pass. The runner/executor distinction is not an isolating proof of the environment flag alone. No old result is overwritten and no numerical threshold changes. [Rejection aggregate](records/legacy-interpreter-numerical-rejections.json).

## Completed primary independent-process reproduction

All90 primary subprocesses are accepted:30 layout/batch/length conditions, three interleaved independent processes each, no rejected primary timing attempt. Every accepted process passes the original FP32 Prefill/Decode/all-layer Conv+SSM checks, actual Graph/Eager check, eight-document complete-answer-probability binding and pretrained/config/basis/packed-source fingerprints. Driver samples observe one CUDA context in each window. This is observed GPU isolation rather than proof of exclusive whole-system use.

The two prespecified batch16 Graph shapes both pass the practical criterion:128/128 request reduction versus matched BASS is12.03% [10.55,13.04] across round-paired processes, and512/64 is7.09% [5.17,8.74]. Brackets are observed minima/maxima, not confidence intervals. Relative to the faster median Full backend, reductions are4.56% [3.86,5.41] and2.99% [2.82,5.41]. The latter are timing comparisons, not confirmed same-quality Full replacement.

### All primary request conditions

| Prefill / Decode | Batch | Mode | Native96 request ms | BASS96 request ms | Faster Full request ms | Native−BASS reduction % |
|---|---:|---|---:|---:|---:|---:|
| 128/128 | 1 | eager | 3634.70 [3619.63,3742.87] | 3950.37 [3889.07,3990.63] | 3703.96 [3680.57,3715.20] (full96) | 8.37 [3.76,8.92] |
| 128/128 | 1 | graph | 328.27 [326.96,340.38] | 367.35 [359.81,368.60] | 330.76 [327.50,331.89] (full96) | 8.77 [7.66,11.00] |
| 128/128 | 16 | eager | 3881.78 [3868.31,3891.83] | 4499.24 [4342.48,4560.29] | 3861.52 [3835.44,3947.70] (full96) | 13.50 [10.61,15.17] |
| 128/128 | 16 | graph | 708.43 [699.11,711.80] | 803.99 [795.79,805.32] | 745.85 [727.20,748.95] (full96) | 12.03 [10.55,13.04] |
| 128/128 | 32 | eager | 4028.62 [4023.19,4066.35] | 4555.99 [4483.53,4653.32] | 4011.65 [3995.83,4086.13] (full96) | 11.69 [9.30,13.42] |
| 128/128 | 32 | graph | 1004.17 [993.13,1009.38] | 1079.08 [1066.88,1096.25] | 1053.51 [1052.18,1054.42] (full96) | 7.96 [5.39,8.40] |
| 512/64 | 1 | eager | 1867.28 [1866.77,1871.23] | 1989.93 [1978.84,2018.12] | 1887.16 [1855.11,1914.05] (full96) | 6.16 [5.66,7.28] |
| 512/64 | 1 | graph | 202.08 [199.56,204.21] | 219.89 [217.22,221.54] | 199.37 [195.59,206.96] (full96) | 7.13 [6.97,9.92] |
| 512/64 | 16 | eager | 2338.01 [2295.48,2358.13] | 2625.37 [2607.63,2635.00] | 2356.05 [2340.92,2363.29] (full96) | 10.95 [10.51,11.97] |
| 512/64 | 16 | graph | 737.07 [712.87,745.84] | 786.48 [781.13,793.28] | 759.81 [753.66,767.48] (nativeFull) | 7.09 [5.17,8.74] |
| 512/64 | 32 | eager | 2737.52 [2711.11,2757.73] | 3044.31 [2999.00,3047.32] | 2776.75 [2774.73,2778.35] (full96) | 10.17 [8.05,10.95] |
| 512/64 | 32 | graph | 1237.57 [1207.25,1238.72] | 1296.63 [1286.45,1299.76] | 1271.80 [1267.76,1276.32] (nativeFull) | 4.55 [3.71,7.12] |

Latency cells are the median and observed range of process medians. Reduction is the median of round-paired ratios, which need not equal one minus the ratio of the displayed latency medians. Faster Full is selected from the lower three-process median of validated Packed Full and Native-API Full, never the fastest single attempt. Both Full backends, fixed SPAR and complete TTFT/TPOT/throughput/allocator fields are retained in the aggregate record.

### Principal Graph TTFT and TPOT

| Prefill / Decode | Layout | TTFT ms | TPOT ms | All-token throughput /s |
|---|---|---:|---:|---:|
| 128/128 | native96 | 159.38 [149.95,164.59] | 4.289 [4.275,4.290] | 5781.8 [5754.4,5858.9] |
| 128/128 | bass96 | 167.89 [155.56,168.01] | 4.980 [4.969,5.002] | 5094.6 [5086.2,5147.1] |
| 128/128 | full96 | 168.21 [154.15,172.21] | 4.481 [4.477,4.502] | 5491.7 [5469.0,5632.6] |
| 128/128 | nativeFull | 159.47 [155.81,161.31] | 4.653 [4.631,4.720] | 5391.7 [5341.9,5471.7] |
| 128/128 | spar | 169.38 [158.41,174.51] | 4.919 [4.914,4.973] | 5130.1 [5049.7,5197.6] |
| 512/64 | native96 | 462.13 [439.05,471.88] | 4.281 [4.278,4.296] | 12503.6 [12356.5,12928.0] |
| 512/64 | bass96 | 470.31 [465.24,477.09] | 4.940 [4.936,4.941] | 11718.0 [11617.5,11798.4] |
| 512/64 | full96 | 496.25 [483.79,498.87] | 4.485 [4.481,4.486] | 11769.4 [11725.1,11955.6] |
| 512/64 | nativeFull | 463.80 [457.88,470.85] | 4.624 [4.622,4.634] | 12129.4 [12008.1,12228.3] |
| 512/64 | spar | 486.69 [483.81,498.12] | 4.921 [4.921,4.923] | 11496.1 [11334.6,11537.1] |

### Actual tensors and process memory

| Layout | Unique weights + packed buffers B | Basis B, included | Active Conv+SSM B/session | Retained adapter B |
|---|---:|---:|---:|---:|
| native96 | 1,461,614,592 | 0 | 39,469,056 | 0 |
| bass96 | 1,476,642,816 | 2,359,296 | 39,518,208 | 0 |
| full96 | 1,474,283,520 | 0 | 52,101,120 | 0 |
| nativeFull | 1,473,386,496 | 0 | 52,101,120 | 0 |
| spar | 1,476,246,528 | 1,963,008 | 39,469,056 | 0 |

Native96 active cache is24.245% below FP32 Full and only0.124% below same-rank BASS; the latter mainly retains extra Conv channels. Native unique deployed weights/buffers are about1.018% below BASS, rather than24%. Serialized selected-trainable-weight artifacts are not full deployed model weights. Basis buffers, adapters after merge and validation/live Graph allocations are accounted separately.

| Batch16 512/64 layout | Lifetime peak allocated GiB | Timed peak allocated GiB | Timed peak reserved GiB |
|---|---:|---:|---:|
| native96 | 7.202 [7.202,7.202] | 2.543 [2.543,2.543] | 3.621 [3.621,3.621] |
| bass96 | 5.941 [5.941,5.941] | 2.594 [2.594,2.594] | 3.615 [3.615,3.615] |
| full96 | 6.054 [6.054,6.054] | 2.791 [2.791,2.791] | 4.180 [4.180,4.180] |
| nativeFull | 4.651 [4.651,4.651] | 2.679 [2.679,2.679] | 4.139 [4.139,4.139] |
| spar | 5.097 [5.097,5.097] | 2.613 [2.613,2.613] | 3.678 [3.678,3.678] |

Lifetime peaks include initialization and numerical validation; timed peaks follow explicit validation-model release and include the live benchmark/cache/Graph objects. Driver-sampled maxima are lower bounds and do not identify exact workspace or HBM traffic. Fixed SPAR uses an unmatched recovery state and scores75.00%/38.75% on the new ranking bank, so it is not a same-quality alternative. Quantized Full has a smaller eager active cache than FP32 native96; no global precision-independent memory Pareto is claimed.

![Three-process model-execution results](figures/resource-reproduction.png)

The figure reports observed ranges across three independent processes, not confidence intervals. Source/quality/checkpoint fingerprints and all accepted/rejected legacy and follow-up conditions are in [the complete aggregate record](records/resource-summary.json). Independent software-stack, cache-reservation and strong shared-training follow-ups have their own result sections. No second-GPU hardware result is inferred from a software repeat.

The higher native lifetime peak is retained as a real harness/conversion cost, not discounted because the reference/parent models are later released. Timed allocation is smaller, but this does not certify a lower cold-load requirement or the minimum possible standalone serving footprint. No kernel-workspace attribution is inferred from allocator differences.

## GHOST2-statistic secondary initializer

The separately frozen same-checkpoint12-process repeat at512/64 batch16 has a Graph request reduction against matched BASS of5.236% [3.216,7.609] in round-paired processes. This is secondary corroboration using its own70.313% primary-bank ranking checkpoint; it does not replace the prespecified initializer or erase the primary Full noninferiority limit. The GHOST2 statistics are a documented mechanism adaptation, not a complete official training/calibration reproduction.

## Independent older-stack status

The initial Torch2.4/CUDA12.1/Mamba2.2.2 preflight exits before numerical evaluation because the inherited precision kernel imports `mamba_ssm.utils.determinism`, absent in that Mamba release. It supplies no timing result. One separately frozen import-only compatibility port, using the verified identity-config branch when deterministic mode is off, completes after the cache probe; its actual result follows below. The old environment and failed source remain unchanged; its final status is reported separately. No second-GPU result has been obtained.

## Completed explicit1GiB active-cache reservation

All12 fresh processes pass the same quality/checkpoint/asset/numerical/Graph gates and observe one CUDA context. The actual allocation admits27 native/BASS96 batch slots and20 Full128 slots under the1,073,741,824-byte Conv+SSM-only reservation; the next batch exceeds it. This is a35% increase in measured cache slots versus FP32 Full, not a searched maximum GPU batch or real serving-session count.

| Layout | Batch | Actual active Conv+SSM B | Next-batch B | Graph model all-token/s | Graph decode-token/s |
|---|---:|---:|---:|---:|---:|
| native96 | 27 | 1,065,664,512 | 1,105,133,568 | 14616.4 [14476.5,14680.9] | 5383.7 [5371.7,5415.2] |
| bass96 | 27 | 1,066,991,616 | 1,106,509,824 | 13942.1 [13916.4,13977.7] | 4774.6 [4762.2,4778.3] |
| full96 | 20 | 1,042,022,400 | 1,094,123,520 | 12763.6 [12710.3,12864.8] | 4176.3 [4175.6,4180.3] |
| nativeFull | 20 | 1,042,022,400 | 1,094,123,520 | 13007.7 [12747.4,13224.8] | 4062.4 [4046.3,4066.7] |

At this reservation, round-paired Graph all-token throughput increases5.03% [3.83,5.03] versus matched BASS at the same batch27, and12.37% [9.46,15.17] versus the faster Full all-token backend at batch20 (Native API). Decode throughput increases12.80% [12.67,13.42] versus BASS and28.79% [28.64,29.66] versus the faster Full decode backend (Packed). Eager all-token gains are9.44% [8.11,10.21] versus BASS and25.24% [24.77,28.40] versus Full. These are observed process ranges of paired throughput ratios, not confidence intervals or the primary5% request-reduction gate.

Weights, basis, Graph pool, allocator reserves and temporary workspaces lie outside this explicit active-state reservation and remain in the full numeric record. Different-batch throughput is separate from equal-batch latency. Full quality noninferiority remains unconfirmed on primary TriviaQA, and official lower-precision Full has smaller active cache; therefore the reservation result is not a same-quality Full Pareto claim, whole-device capacity maximum or measured service goodput.

Precision scope: weights, live recurrent states and outputs areFP32, while the inherited SSD correction usesFP64 transition-prefix accumulation/subtraction beforeFP32 exponentiation/state/output. This common arithmetic correction is included in all main compared layouts. Native-API Full denotes the model interface with this correctness fix, not unmodified stock kernels. No official peak-performance or arbitrary-hardware claim follows from the controlled stack. The older-stack blocker belongs to this inherited precision executor, not to all official Mamba/Quamba functionality.

## Completed bounded older-stack compatibility port

The import-only fallback resolves the missing utility without editing the old environment. All12 formal512/64 batch16 processes pass unchanged checkpoint/asset/probability, FP32 and Graph gates in observed single-context windows. The port uses Python3.12.3, Torch2.4.0+cu121, CUDA12.1, Triton3.0.0, Mamba2.2.2 and causal-conv1d1.4.0. It is a compatibility port of the precision-corrected executor, not an unmodified official old-stack benchmark.

| Layout | Eager request ms | Graph request ms |
|---|---:|---:|
| bass96 | 2376.94 [2374.93,2395.57] | 1009.03 [1008.88,1009.32] |
| full96 | 2195.63 [2189.77,2246.10] | 1066.70 [1066.66,1066.75] |
| native96 | 2108.82 [2097.89,2139.56] | 959.46 [959.25,959.89] |
| nativeFull | 2429.51 [2425.22,2447.04] | 1062.20 [1061.84,1062.32] |

Native-versus-BASS Graph reduction is4.912% [4.898,4.919], positive in all three rounds but below5%. Thus direction replicates, while the primary practical5% effect size is not established as software-stack-invariant. Do not round4.912% up to a passing result. Native-versus-faster-Full Graph reduction is9.672% [9.601,9.702], a timing-only contrast with the original Full-quality limitation. Eager and all individual process records remain in the full aggregate.

Cold preflight and compilation take591s before the numerical/Graph result; this cost is retained in the process ledger. Cache warmth differs from the primary run, so no cross-stack cold-start superiority is inferred. The initial unpatched failure and legacy nine numerical rejections remain excluded. Actual second-GPU hardware generalization is UNCONFIRMED; BF16 and Nsight remain BLOCKED.

## Final resource ledger

Recorded experiment subprocess wall totals21.189–21.222 hours, plus0.183 hours of separately labeled interruption estimates. The logged execution calendar span is12.819 hours, including waits and overlap; neither is exclusive GPU time. Observed exit brackets are not statistical confidence intervals. Unobserved intervals are not silently reconstructed.

The33 saved recovery trajectories contain14,247,686 supervised positions; intermediate84/680 artifacts in a longer run are counted once, while separately restarted screens remain campaign cost. Teacher time is a component of training wall time rather than an additional process charge. Shared-efficiency transient updates and incomplete pilots are separate from saved recovery supervision. Available whole-device GPU utilization/power summaries include contention and are not attributed to an individual process. [Process resource ledger](records/process-resource-ledger.json) · [Training denominators](records/training-accounting.json) · [Final verification](receipts/final-numeric-verification.json).
