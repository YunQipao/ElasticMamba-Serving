"""Checkpoint-bound independent-process performance, retaining rejected attempts."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import statistics

from .phase5_evaluation import emit
from .phase9_stats import load


def span(values):
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values)} if values else None


def resources(records, expected_assets=None):
    quality = {hashlib.sha256(p.read_bytes()).hexdigest(): load(p)
               for p in records.glob('*/370/**/*-quality.json')}
    grouped = defaultdict(list)
    rejected = []
    for path in sorted(records.glob('*/370/perf/*.json')):
        row = load(path)
        if not all(key in row for key in ('batch', 'layout', 'passed')):
            continue
        kind = path.relative_to(records).parts[0]
        match = re.search(r'-r([123])(?:-attempt[12])?$', path.stem)
        round_number = int(match[1]) if match else None
        if kind in ('perfproof', 'softperf', 'cacheperf', 'softcompat'):
            name = re.sub(r'-[0-9]+l-[0-9]+b-r[123]-attempt[12]$', '', path.stem)
        else:
            name = 'nativeFull' if path.stem.startswith('nativeFull-') else row['layout']
        receipt = quality.get(row.get('quality_sha256'))
        bound = bool(receipt and receipt['checkpoint_sha256'] == row['checkpoint_sha256']
                     and receipt['layout'] == row['layout'])
        asset_bound = None
        if kind in ('perfproof', 'softperf', 'cacheperf', 'softcompat'):
            bound = bound and bool((row.get('quality_probe') or {}).get('gate', {}).get('pass'))
            inputs = row.get('input_fingerprints', {})
            required = ('pretrained_weights', 'config', 'basis', 'packed_source')
            asset_bound = bool(expected_assets and all(
                inputs.get(key) and inputs[key] == expected_assets.get(key, {}).get('sha256') for key in required))
            if inputs.get('plans'):
                asset_bound = asset_bound and inputs['plans'] == expected_assets.get('plans', {}).get('sha256')
            if inputs.get('order'):
                rank = '64' if row['layout'].endswith('64') else '96'
                asset_bound = asset_bound and inputs['order'] == expected_assets.get('ghost2_order_'+rank, {}).get('sha256')
            bound = bound and asset_bound
        window_path = path.parent.parent/'windows'/(path.stem+'-window.json')
        if window_path.exists():
            window = load(window_path)
            quiet = bool(window.get('clean'))
            window_scope = 'isolated subprocess with two-second driver sampling'
        else:
            observation = path.parent.parent/'timing-window-observations.json'
            expected = (f"perf-{row['layout']}-{row['prefill']}-{row['batch']}-{round_number}" if kind == 'core'
                        else f"{row['layout']}-r{round_number}" if kind == 'envperf'
                        else f"{name}-{row['prefill']}-{row['batch']}-r{round_number}")
            observed = [v for v in load(observation) if v['stage'] == expected] if observation.exists() else []
            quiet = bool(observed and max(v['cuda_contexts_observed'] for v in observed) == 1
                         and all(v['query_returncode'] == 0 for v in observed))
            window = {'samples': len(observed), 'maximum_observed_cuda_contexts':
                      max((v['cuda_contexts_observed'] for v in observed), default=None)}
            window_scope = 'legacy five-second context observation; unknown windows rejected'
        bench = row.get('benchmark', {})
        cache_reservation = None
        cache_budget_pass = True
        if kind == 'cacheperf':
            budget_file = records/kind/'370/cache-budget.json'
            reservation = load(budget_file) if budget_file.exists() else {}
            active = row['conv_bytes']+row['ssm_bytes']
            limit = reservation.get('budget_bytes', 0)
            next_batch = active*(row['batch']+1)/row['batch']
            cache_budget_pass = bool(reservation.get('batch_by_layout', {}).get(name) == row['batch']
                                     and 0 < active <= limit < next_batch and active % row['batch'] == 0)
            cache_reservation = {'budget_bytes': limit, 'actual_active_bytes': active,
                                 'next_batch_active_bytes_by_linear_tensor_shape': int(next_batch),
                                 'pass': cache_budget_pass, 'scope': 'active Conv+SSM only, not total device memory'}
        accepted = bool(round_number and bound and quiet and row['passed'] and bench.get('graph_pass') and cache_budget_pass)
        record = {'round': round_number, 'source': str(path.relative_to(records)), 'accepted': accepted,
                  'checkpoint_sha256': row['checkpoint_sha256'], 'quality_sha256': row['quality_sha256'],
                  'quality_binding_pass': bound, 'fp32_pass': row['passed'],
                  'asset_binding_pass': asset_bound,
                  'quality_probe': row.get('quality_probe'), 'input_fingerprints': row.get('input_fingerprints'),
                  'graph_pass': bench.get('graph_pass', False), 'window': window, 'window_scope': window_scope,
                  'weights_and_packed_buffers_bytes': row['weight_and_packed_buffer_bytes'],
                  'basis_bytes_included_in_weights': row['basis_bytes'],
                  'adapter_tensor_bytes_before_merge': row.get('adapter_bytes_before_merge'),
                  'adapter_tensor_bytes_retained': row.get('retained_adapter_bytes'),
                  'conv_bytes': row['conv_bytes'], 'ssm_bytes': row['ssm_bytes'],
                  'physical_state_ranks': row.get('ranks'),
                  'precision': row.get('precision'), 'cache_reservation': cache_reservation,
                  'timing': {mode: {metric: statistics.median(r[metric] for r in rows)
                                    for metric in rows[0]} for mode, rows in bench.get('timing', {}).items() if rows},
                  'allocator': {key: bench[key] for key in (
                      'peak_allocated_mixed_process', 'peak_reserved_mixed_process',
                      'process_lifetime_peak_allocated_bytes', 'process_lifetime_peak_reserved_bytes',
                      'graph_capture_allocator_delta_bytes', 'cold_request_ms', 'capture_ms') if key in bench}}
        key = (kind, name, row['batch'], row['prefill'], row['decode'])
        grouped[key].append(record)
        if not accepted:
            rejected.append({'condition': list(key), **record})
    conditions, accepted_groups = {}, {}
    for key, rows in sorted(grouped.items()):
        selected = {}
        for row in rows:
            if row['accepted']:
                if row['round'] in selected:
                    raise ValueError('two accepted attempts for one round; never select by latency')
                selected[row['round']] = row
        clean = list(selected.values())
        fingerprints = {(r['checkpoint_sha256'], r['quality_sha256']) for r in clean}
        if len(fingerprints) > 1:
            raise ValueError('cannot combine checkpoints or quality endpoints')
        name = ':'.join(map(str, key))
        conditions[name] = {'kind': key[0], 'name': key[1], 'batch': key[2], 'prefill': key[3], 'decode': key[4],
                            'accepted_processes': len(clean), 'formal_complete': set(selected) == {1, 2, 3},
                            'processes': clean, 'rejected_attempts': len(rows)-len(clean),
                            'timing': {mode: {metric: span([r['timing'][mode][metric] for r in clean])
                                              for metric in clean[0]['timing'][mode]}
                                       for mode in ('eager', 'graph') if clean and all(mode in r['timing'] for r in clean)},
                            'scope': 'median and observed range across independent processes; not a confidence interval from three samples; unique weights include basis buffers; allocator peaks exclude untracked driver allocations'}
        if conditions[name]['formal_complete']:
            accepted_groups[key] = selected
    comparisons = {}
    strongest_full = {}
    for key, native in accepted_groups.items():
        kind, name, batch, prefill, decode = key
        if name not in ('native96', 'ghostpair-ghost96'):
            continue
        prefix = 'ghostpair-' if name.startswith('ghostpair-') else ''
        for mode in ('eager', 'graph'):
            full_candidates = [(ref, accepted_groups[(kind, ref, batch, prefill, decode)])
                               for ref in (prefix+'full96', prefix+'nativeFull')
                               if (kind, ref, batch, prefill, decode) in accepted_groups]
            full_candidates = [(ref, peer) for ref, peer in full_candidates
                               if all(mode in r['timing'] for r in (*native.values(), *peer.values()))]
            if full_candidates:
                ref, peer = min(full_candidates, key=lambda pair: statistics.median(
                    r['timing'][mode]['request_ms'] for r in pair[1].values()))
                reductions = [1-native[i]['timing'][mode]['request_ms']/peer[i]['timing'][mode]['request_ms']
                              for i in (1, 2, 3)]
                strongest_full[':'.join(map(str, key))+':'+mode] = {
                    'reference_name': ref, 'available_validated_full_layouts': len(full_candidates),
                    'request_reduction_fraction': span(reductions),
                    'selection': 'lower three-process median of validated Full layouts at this condition, never fastest individual retry',
                    'scope': 'timing comparison only; separate Full quality gate and unavailable-layout limits still apply'}
            for ref in (prefix+'bass96', prefix+'full96', prefix+'nativeFull'):
                peer = accepted_groups.get((kind, ref, batch, prefill, decode))
                if peer and all(mode in r['timing'] for r in (*native.values(), *peer.values())):
                    reductions = [1-native[i]['timing'][mode]['request_ms']/peer[i]['timing'][mode]['request_ms']
                                  for i in (1, 2, 3)]
                    comparisons[':'.join(map(str, key))+':'+mode+':vs-'+ref] = {
                        'request_reduction_fraction': span(reductions),
                        'practical_5percent_repeatability_pass': statistics.median(reductions) >= .05 and min(reductions) > 0,
                        'native_checkpoint_sha256': native[1]['checkpoint_sha256'],
                        'reference_checkpoint_sha256': peer[1]['checkpoint_sha256'],
                        'scope': 'round-paired independent processes; positive means lower request latency; observed process range'}
    cache_comparisons = {}
    cache_native = [(key, value) for key, value in accepted_groups.items()
                    if key[0] == 'cacheperf' and key[1] == 'native96']
    for key, native in cache_native:
        for mode in ('eager', 'graph'):
            for label, names in (('matched_bass', ('bass96',)), ('strongest_full', ('full96', 'nativeFull'))):
                candidates = [(peer_key, values) for peer_key, values in accepted_groups.items()
                              if peer_key[0] == 'cacheperf' and peer_key[1] in names
                              and peer_key[3:] == key[3:]]
                for metric in ('all_tokens_per_s', 'decode_tokens_per_s'):
                    usable = [(peer_key, values) for peer_key, values in candidates
                              if all(metric in r['timing'].get(mode, {})
                                     for r in (*native.values(), *values.values()))]
                    if not usable:
                        continue
                    ref_key, peer = max(usable, key=lambda pair: statistics.median(
                        r['timing'][mode][metric] for r in pair[1].values()))
                    gains = [native[i]['timing'][mode][metric]/peer[i]['timing'][mode][metric]-1
                             for i in (1, 2, 3)]
                    cache_comparisons[':'.join(map(str, key))+':'+mode+':'+metric+':vs-'+label] = {
                        'native_batch': key[2], 'reference_batch': ref_key[2],
                        'reference_name': ref_key[1], 'throughput_increase_fraction': span(gains),
                        'state_budget_bytes': native[1]['cache_reservation']['budget_bytes'],
                        'scope': 'different batches at the same explicit active-cache reservation; model token throughput, not serving goodput, whole-device maximum or same-quality Full claim'}
    missing_outputs = []
    for window_path in sorted(records.glob('*/370/windows/*-window.json')):
        output_path = window_path.parent.parent/'perf'/(window_path.name.removesuffix('-window.json')+'.json')
        if not output_path.exists() or not all(k in load(output_path) for k in ('batch', 'layout', 'passed')):
            missing_outputs.append({'source': str(window_path.relative_to(records)),
                                    'window': load(window_path),
                                    'scope': 'failed/admission-only attempt without a complete performance record; not omitted or interpreted as a timing pass'})
    return {'conditions': conditions, 'comparisons': comparisons, 'rejected_attempts': rejected,
            'windows_without_complete_performance_output': missing_outputs,
            'strongest_validated_full_comparisons': strongest_full,
            'active_cache_budget_comparisons': cache_comparisons,
            'scope': 'no same-quality Pareto claim without the separate quality gate; active and pause storage lifecycles remain distinct'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-assets', type=Path,
                        help='Required asset fingerprint receipt for current formal-process acceptance')
    args = parser.parse_args()
    emit(args.output, resources(args.records, load(args.expected_assets) if args.expected_assets else None))


if __name__ == '__main__':
    main()
