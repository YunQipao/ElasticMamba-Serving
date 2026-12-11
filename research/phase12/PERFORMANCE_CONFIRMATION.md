# Phase12 exact-checkpoint resource confirmation

Artifact roles full96/full64 both retain physicalFull128, adapting96/64 rows; nativeFull/full64native are Native-API execution of those same Full checkpoints. bass96e128 retains96 state coordinates while adapting all128 original B/C rows.

Accepted execution processes: 64; completed three-round conditions: 16/16; rejected/incomplete attempts: 0; windows without measurement files: 0. Execution acceptance alone is not statistical quality acceptance.

## Main batch16 model requests

Medians and observed ranges across independent processes are not confidence intervals. Timing uses synchronized host perf_counter elapsed around model Prefill/Decode, including launch overhead, not isolated CUDA-event kernel time. Graph means Eager Prefill plus captured Decode. Each process contains three interleaved inner Eager/Graph trials.

| Role | H/D | Accepted rounds | Eager request ms | Graph request ms | Graph TTFT ms | Graph TPOT ms |
|---|---|---:|---|---|---|---|
|bass64|128/128|3/3|4394.176 [4334.575,4607.794]|736.569 [732.724,742.628]|137.147 [136.569,145.568]|4.617 [4.614,4.735]|
|bass64|512/64|3/3|2574.483 [2545.022,2599.203]|737.911 [722.269,748.733]|442.306 [425.928,453.057]|4.622 [4.619,4.630]|
|bass96e128|128/128|3/3|4444.880 [4414.928,4461.091]|792.292 [786.040,809.613]|152.307 [149.740,167.173]|5.000 [4.962,5.019]|
|bass96e128|512/64|3/3|2576.525 [2553.449,2597.021]|785.515 [779.253,792.957]|469.341 [462.868,476.578]|4.944 [4.941,4.944]|
|full64|128/128|3/3|3884.371 [3847.568,3944.614]|733.065 [732.625,753.954]|159.451 [158.588,169.026]|4.485 [4.482,4.554]|
|full64|512/64|3/3|2328.229 [2312.345,2337.972]|779.356 [773.850,786.351]|492.486 [486.889,499.197]|4.482 [4.482,4.487]|
|full64native|128/128|3/3|4344.026 [4285.541,4359.116]|745.686 [743.878,768.361]|150.395 [148.226,155.936]|4.668 [4.637,4.739]|
|full64native|512/64|3/3|2518.079 [2495.617,2576.157]|757.579 [757.578,759.547]|461.342 [461.260,463.340]|4.628 [4.628,4.630]|
|full96|128/128|3/3|3897.036 [3871.143,3918.322]|745.442 [727.786,745.980]|170.771 [153.634,170.814]|4.490 [4.486,4.493]|
|full96|512/64|3/3|2335.666 [2297.292,2342.021]|767.740 [762.584,774.321]|480.821 [475.356,487.697]|4.483 [4.480,4.487]|
|native64|128/128|3/3|3859.456 [3841.830,3955.991]|655.282 [647.281,655.452]|146.087 [139.722,146.165]|3.978 [3.965,3.979]|
|native64|512/64|3/3|2296.844 [2227.395,2346.187]|675.308 [650.884,676.159]|422.091 [397.574,422.786]|3.958 [3.956,3.959]|
|native96|128/128|3/3|3995.662 [3804.864,4030.092]|709.908 [699.769,727.962]|161.595 [150.325,165.427]|4.293 [4.285,4.395]|
|native96|512/64|3/3|2351.159 [2294.419,2391.798]|735.411 [721.430,747.075]|461.220 [447.818,472.719]|4.284 [4.274,4.286]|
|nativeFull|128/128|3/3|4324.951 [4289.934,4336.086]|745.866 [745.814,753.286]|152.453 [150.119,159.843]|4.636 [4.636,4.644]|
|nativeFull|512/64|3/3|2582.572 [2576.950,2586.774]|765.044 [752.018,765.352]|468.956 [455.593,469.163]|4.628 [4.626,4.629]|

## Round-paired reductions

| Comparison | Median request reduction % [process range] | Frozen >=5% and positive-all-rounds gate |
|---|---|---|
|native64:16:128:128:eager:vs-bass64|12.169 [8.734,16.623]|PASS|
|native64:16:128:128:eager:vs-full64|-0.309 [-1.844,2.606]|NOT MET|
|native64:16:128:128:eager:vs-full64native|11.155 [7.690,11.867]|PASS|
|native64:16:128:128:graph:vs-bass64|11.739 [10.569,12.122]|PASS|
|native64:16:128:128:graph:vs-full64|11.649 [10.587,13.087]|PASS|
|native64:16:128:128:graph:vs-full64native|12.986 [12.124,14.695]|PASS|
|native64:16:512:64:eager:vs-bass64|11.633 [7.813,13.482]|PASS|
|native64:16:512:64:eager:vs-full64|1.348 [-1.464,4.730]|NOT MET|
|native64:16:512:64:eager:vs-full64native|7.965 [6.826,13.538]|PASS|
|native64:16:512:64:graph:vs-bass64|9.807 [6.384,11.794]|PASS|
|native64:16:512:64:graph:vs-full64|13.351 [12.624,17.227]|PASS|
|native64:16:512:64:graph:vs-full64native|11.091 [10.747,14.084]|PASS|
|native96:16:128:128:eager:vs-bass96e128|10.433 [9.332,13.818]|PASS|
|native96:16:128:128:eager:vs-full96|-1.974 [-4.106,2.365]|NOT MET|
|native96:16:128:128:eager:vs-nativeFull|6.860 [6.818,12.251]|PASS|
|native96:16:128:128:graph:vs-bass96e128|10.398 [7.389,13.567]|PASS|
|native96:16:128:128:graph:vs-full96|2.457 [2.345,6.195]|NOT MET|
|native96:16:128:128:graph:vs-nativeFull|4.821 [2.394,7.105]|NOT MET|
|native96:16:512:64:eager:vs-bass96e128|8.747 [6.331,11.652]|PASS|
|native96:16:512:64:eager:vs-full96|-0.390 [-4.114,1.766]|NOT MET|
|native96:16:512:64:eager:vs-nativeFull|9.108 [7.387,10.964]|PASS|
|native96:16:512:64:graph:vs-bass96e128|5.786 [5.626,8.158]|PASS|
|native96:16:512:64:graph:vs-full96|3.563 [3.519,6.032]|NOT MET|
|native96:16:512:64:graph:vs-nativeFull|3.912 [0.657,5.701]|NOT MET|

Reductions are median_r(1−native_r/reference_r), which can differ from1−ratio of the displayed medians. The faster valid Full backend is selected by its three-process median, not its fastest retry. See the aggregate for selection and all TTFT/TPOT/throughput values. The Native96 quality condition is the separately evaluated openEM endpoint; several primary ranking intervals remain inconclusive. State64 meets its reserved ranking margin, whereas Wikipedia openEM does not. These different endpoints and training recipes must not be merged into a universal capacity Pareto claim.

## Actual storage and cold-process stages

Use principal512/64 samples below. Unique weights include packed buffers and the basis; do not add basis twice. Runtime adapter storage is zero after merging.

| Role | Active bytes/slot | Weight+buffer MiB | Basis MiB, included | First request seconds [range] | Timed allocated GiB [range] | Lifecycle allocated GiB [range] |
|---|---:|---:|---:|---|---|---|
|native96|39,469,056|1393.904|0.000|12.825 [12.802,12.972]|2.542 [2.542,2.542]|7.891 [7.891,7.891]|
|bass96e128|39,518,208|1408.236|2.250|12.995 [12.991,13.169]|2.594 [2.594,2.594]|6.639 [6.639,6.639]|
|full96|52,101,120|1405.986|0.000|12.902 [12.812,13.338]|2.791 [2.791,2.791]|6.833 [6.833,6.833]|
|nativeFull|52,101,120|1405.131|0.000|13.216 [13.097,13.302]|2.679 [2.679,2.679]|5.288 [5.288,5.288]|
|native64|26,836,992|1381.822|0.000|9.861 [9.859,9.928]|2.322 [2.322,2.322]|7.648 [7.648,7.648]|
|bass64|26,935,296|1407.486|1.500|10.243 [10.197,10.414]|2.396 [2.396,2.396]|6.435 [6.435,6.435]|
|full64|52,101,120|1405.986|0.000|12.709 [12.702,12.742]|2.791 [2.791,2.791]|6.833 [6.833,6.833]|
|full64native|52,101,120|1405.131|0.000|13.091 [13.090,13.277]|2.679 [2.679,2.679]|5.288 [5.288,5.288]|

Allocated-byte peaks above are not total driver memory. Reserved and driver-observed lifetime figures across both principal shapes follow; driver samples are lower bounds taken every2s, attributable to this subprocess only in accepted single-context windows.

| Role | Module-ready seconds [range] | Lifecycle reserved GiB [range] | Driver-sampled peak GiB [range] |
|---|---|---|---|
|native96|9.690 [8.915,25.341]|11.151 [10.939,11.363]|20.960 [18.484,21.580]|
|bass96e128|9.955 [8.896,12.716]|9.652 [9.439,9.865]|19.656 [17.701,20.082]|
|full96|9.335 [8.743,10.402]|9.846 [9.623,10.068]|20.062 [18.490,20.285]|
|nativeFull|9.312 [8.322,10.399]|8.316 [8.170,8.463]|18.387 [16.771,18.680]|
|native64|10.353 [8.603,11.782]|11.225 [11.014,11.436]|14.980 [13.953,15.191]|
|bass64|9.935 [9.292,10.604]|9.725 [9.512,9.938]|13.268 [10.887,13.693]|
|full64|10.114 [8.821,11.062]|9.801 [9.578,10.023]|19.387 [17.414,20.240]|
|full64native|8.555 [8.221,9.732]|8.271 [8.125,8.418]|18.488 [16.727,18.635]|

The largest observed first-request probe is295.682s. Preserve this cost rather than dropping cold outliers. Module-ready time, first-request peak and driver-sampled peak remain in per-process records. Persistent compiler disk caches are shared and validation/conversion parents remain resident, so this is not minimal standalone deployment loading. Lifecycle peaks can be larger for native even when timed/cache bytes are lower.

## Secondary shape and active-budget screens

These are single-process observations, not replicated speed claims. A1GiB reservation constrains Conv+SSM only; weights, workspaces, Graph pools and temporary tensors are outside it. It does not establish whole-GPU session capacity or service goodput.

| Role | Batch, H/D | Accepted | Graph request ms | Active reservation bytes | Next slot exceeds1GiB? |
|---|---|---:|---:|---:|---|
|bass64|1, 512/64|1|215.082 [215.082,215.082]|not this screen|not tested|
|bass64|32, 512/64|1|1177.852 [1177.852,1177.852]|not this screen|not tested|
|bass64|39, 512/64|1|1436.147 [1436.147,1436.147]|1050476544|True|
|bass96|16, 512/64|1|788.466 [788.466,788.466]|not this screen|not tested|
|bass96e128|1, 512/64|1|216.946 [216.946,216.946]|not this screen|not tested|
|bass96e128|27, 512/64|1|1132.278 [1132.278,1132.278]|1066991616|True|
|bass96e128|32, 512/64|1|1285.554 [1285.554,1285.554]|not this screen|not tested|
|full128|16, 512/64|1|781.192 [781.192,781.192]|not this screen|not tested|
|full64|20, 512/64|1|896.459 [896.459,896.459]|1042022400|True|
|full64native|20, 512/64|1|866.990 [866.990,866.990]|1042022400|True|
|native64|1, 512/64|1|199.502 [199.502,199.502]|not this screen|not tested|
|native64|32, 512/64|1|1085.360 [1085.360,1085.360]|not this screen|not tested|
|native64|40, 512/64|1|1396.141 [1396.141,1396.141]|1073479680|True|
|native96|1, 512/64|1|196.588 [196.588,196.588]|not this screen|not tested|
|native96|27, 512/64|1|1035.495 [1035.495,1035.495]|1065664512|True|
|native96|32, 512/64|1|1222.894 [1222.894,1222.894]|not this screen|not tested|

The40-versus39 native64/BASS64 slot result, if accepted, is near this exact byte boundary; their same-rank active bytes differ only through Conv layout. It is not a general large capacity multiplier. FP32Full comparisons also do not dominate active mixed-precision/quantized Full: the inherited officialW8A8 reference uses25,608,192 active bytes/slot under a different quality/training setup. Pause-payloadINT8 is a separate lifecycle.

## Scope and exclusions

All accepted processes pass explicit Prefill/Decode/Conv/SSM, Graph logit/cache, real-document probability, exact-checkpoint/input/asset and clean-window validation. The inherited common FP64 transition-prefix repair is retained withFP32 persistent tensors; this is not unmodified stock execution or all-intermediates-FP32. Historical90 processes are not rerun or pooled. The older same-GPU software-port reduction4.912% remains below its original5% gate. No second-GPU, BF16 or Nsight HBM/L2 result is inferred. Rejected and missing work stays in the aggregate; no latency-based attempt selection is permitted.
