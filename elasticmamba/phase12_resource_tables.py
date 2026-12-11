"""Render checkpoint-bound tables from validated aggregates, including rejected work."""
import argparse
import json
from pathlib import Path
from statistics import median


def spread(v,scale=1):
    return f'{scale*v["median"]:.3f} [{scale*v["min"]:.3f},{scale*v["max"]:.3f}]' if v else 'UNTESTED'


def render(p,q):
    text='# Phase12 exact-checkpoint resource confirmation\n\nArtifact roles full96/full64 both retain physicalFull128, adapting96/64 rows; nativeFull/full64native are Native-API execution of those same Full checkpoints. bass96e128 retains96 state coordinates while adapting all128 original B/C rows.\n\n'
    accepted=sum(v['accepted_processes'] for v in p['conditions'].values())
    complete=sum(v['formal_complete'] for v in p['conditions'].values())
    text+=f"Accepted execution processes: {accepted}; completed three-round conditions: {complete}/16; rejected/incomplete attempts: {len(p['rejected_attempts'])}; windows without measurement files: {len(p['windows_without_measurements'])}. Execution acceptance alone is not statistical quality acceptance.\n\n"
    names={'native96':'B-native96-12101-2732','bass96e128':'B-bass96e128-12101-2732','full96':'B-full96-12101-2732','nativeFull':'B-full96-12101-2732','native64':'P10-native64-11101-ordinary-2732','bass64':'P10-bass64-11101-ordinary-2732','full64':'P10-full64-11101-ordinary-2732','full64native':'P10-full64-11101-ordinary-2732'}
    text+='## Main batch16 model requests\n\nMedians and observed ranges across independent processes are not confidence intervals. Timing uses synchronized host perf_counter elapsed around model Prefill/Decode, including launch overhead, not isolated CUDA-event kernel time. Graph means Eager Prefill plus captured Decode. Each process contains three interleaved inner Eager/Graph trials.\n\n| Role | H/D | Accepted rounds | Eager request ms | Graph request ms | Graph TTFT ms | Graph TPOT ms |\n|---|---|---:|---|---|---|---|\n'
    for key,c in sorted(p['conditions'].items()):
        if not key.endswith(':primary'):continue
        role=c['role'];arm=q['arms'][names[role]]
        if any(z['checkpoint_sha256']!=arm['checkpoint_sha256'] for z in c['processes']):raise ValueError('quality/runtime checkpoint mismatch')
        t=c['timing'];e=t.get('eager',{});g=t.get('graph',{})
        text+=f"|{role}|{c['prefill']}/{c['decode']}|{c['accepted_processes']}/3|{spread(e.get('request_ms'))}|{spread(g.get('request_ms'))}|{spread(g.get('ttft_ms'))}|{spread(g.get('tpot_ms'))}|\n"
    text+='\n## Round-paired reductions\n\n| Comparison | Median request reduction % [process range] | Frozen >=5% and positive-all-rounds gate |\n|---|---|---|\n'
    for key,c in sorted(p['comparisons'].items()):
        text+=f"|{key}|{spread(c['request_reduction_fraction'],100)}|{'PASS' if c['practical_5percent_repeatability_pass'] else 'NOT MET'}|\n"
    text+='\nReductions are median_r(1−native_r/reference_r), which can differ from1−ratio of the displayed medians. The faster valid Full backend is selected by its three-process median, not its fastest retry. See the aggregate for selection and all TTFT/TPOT/throughput values. The Native96 quality condition is the separately evaluated openEM endpoint; several primary ranking intervals remain inconclusive. State64 meets its reserved ranking margin, whereas Wikipedia openEM does not. These different endpoints and training recipes must not be merged into a universal capacity Pareto claim.\n'
    text+='\n## Actual storage and cold-process stages\n\nUse principal512/64 samples below. Unique weights include packed buffers and the basis; do not add basis twice. Runtime adapter storage is zero after merging.\n\n| Role | Active bytes/slot | Weight+buffer MiB | Basis MiB, included | First request seconds [range] | Timed allocated GiB [range] | Lifecycle allocated GiB [range] |\n|---|---:|---:|---:|---|---|---|\n'
    for role in names:
        c=p['conditions'].get(role+':16:512:64:primary')
        if not c or not c['processes']:continue
        rows=c['processes'];x=rows[0]
        if len({z['active_bytes_per_slot'] for z in rows})!=1:raise ValueError('cache shape changed')
        def bounds(values):return {'median':median(values),'min':min(values),'max':max(values)}
        first=bounds([z['cold_process_stages']['first_eager_request_before_validation_ms']/1000 for z in rows])
        timed=bounds([z['allocator']['peak_allocated_mixed_process']/2**30 for z in rows]);life=bounds([z['allocator']['process_lifetime_peak_allocated_bytes']/2**30 for z in rows])
        text+=f"|{role}|{x['active_bytes_per_slot']:,}|{x['weights_and_packed_buffers_bytes']/2**20:.3f}|{x['basis_bytes_included']/2**20:.3f}|{spread(first)}|{spread(timed)}|{spread(life)}|\n"
    text+='\nAllocated-byte peaks above are not total driver memory. Reserved and driver-observed lifetime figures across both principal shapes follow; driver samples are lower bounds taken every2s, attributable to this subprocess only in accepted single-context windows.\n\n| Role | Module-ready seconds [range] | Lifecycle reserved GiB [range] | Driver-sampled peak GiB [range] |\n|---|---|---|---|\n'
    for role in names:
        rows=[z for k,c in p['conditions'].items() if k.endswith(':primary') and c['role']==role for z in c['processes']]
        if not rows:continue
        def bounds(values):return {'median':median(values),'min':min(values),'max':max(values)}
        ready=bounds([z['cold_process_stages']['module_entry_to_model_ready_s'] for z in rows])
        reserved=bounds([z['allocator']['process_lifetime_peak_reserved_bytes']/2**30 for z in rows])
        sampled=[z['window'].get('sampled_compute_context_memory_peak_MiB') for z in rows]
        sampled=[v/1024 for v in sampled if v is not None]
        text+=f"|{role}|{spread(ready)}|{spread(reserved)}|{spread(bounds(sampled)) if sampled else 'unavailable'}|\n"
    allrows=[z for c in p['conditions'].values() for z in c['processes']]
    if allrows:
        first=max(z['cold_process_stages']['first_eager_request_before_validation_ms']/1000 for z in allrows)
        text+=f'\nThe largest observed first-request probe is{first:.3f}s. Preserve this cost rather than dropping cold outliers. Module-ready time, first-request peak and driver-sampled peak remain in per-process records. Persistent compiler disk caches are shared and validation/conversion parents remain resident, so this is not minimal standalone deployment loading. Lifecycle peaks can be larger for native even when timed/cache bytes are lower.\n'
    text+='\n## Secondary shape and active-budget screens\n\nThese are single-process observations, not replicated speed claims. A1GiB reservation constrains Conv+SSM only; weights, workspaces, Graph pools and temporary tensors are outside it. It does not establish whole-GPU session capacity or service goodput.\n\n| Role | Batch, H/D | Accepted | Graph request ms | Active reservation bytes | Next slot exceeds1GiB? |\n|---|---|---:|---:|---:|---|\n'
    for key,c in sorted(p['conditions'].items()):
        if not key.endswith(':screen'):continue
        rows=c['processes'];z=rows[0] if rows else {};b=z.get('active_cache_reservation');g=c['timing'].get('graph',{})
        text+=f"|{c['role']}|{c['batch']}, {c['prefill']}/{c['decode']}|{len(rows)}|{spread(g.get('request_ms'))}|{b['active_bytes'] if b else 'not this screen'}|{b['boundary_pass'] if b else 'not tested'}|\n"
    text+='\nThe40-versus39 native64/BASS64 slot result, if accepted, is near this exact byte boundary; their same-rank active bytes differ only through Conv layout. It is not a general large capacity multiplier. FP32Full comparisons also do not dominate active mixed-precision/quantized Full: the inherited officialW8A8 reference uses25,608,192 active bytes/slot under a different quality/training setup. Pause-payloadINT8 is a separate lifecycle.\n\n## Scope and exclusions\n\nAll accepted processes pass explicit Prefill/Decode/Conv/SSM, Graph logit/cache, real-document probability, exact-checkpoint/input/asset and clean-window validation. The inherited common FP64 transition-prefix repair is retained withFP32 persistent tensors; this is not unmodified stock execution or all-intermediates-FP32. Historical90 processes are not rerun or pooled. The older same-GPU software-port reduction4.912% remains below its original5% gate. No second-GPU, BF16 or Nsight HBM/L2 result is inferred. Rejected and missing work stays in the aggregate; no latency-based attempt selection is permitted.\n'
    return text


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--performance',type=Path,required=True);p.add_argument('--quality',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(render(json.loads(a.performance.read_text()),json.loads(a.quality.read_text())))

if __name__=='__main__':main()
