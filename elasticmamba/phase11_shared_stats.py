"""Deduplicate incremental shared-training receipts and enforce numerical gates."""
import argparse
import hashlib
from pathlib import Path

from .checkpoint_gate import passes
from .phase5_evaluation import emit
from .phase9_stats import load


MODES = ('gradient_accumulation', 'checkpoint_accumulation', 'layer_checkpoint',
         'shared_history', 'checkpoint', 'independent')


def summarize(records):
    output = {'conditions': {}, 'gradient_diagnostics': {},
              'scope': 'Measured reference implementation, not official Tree Training reproduction. '
              'Three repeated updates within a process are not independent process replications. '
              'A tested branch bound is not the hardware capacity maximum.'}
    files = [records/'shared/370/shared.json', *sorted((records/'sharedstrong/370').glob('strong-*.json'))]
    for path in files:
        if not path.exists():
            continue
        kind = path.relative_to(records).parts[0]
        latest = {}
        for row in load(path):
            latest[(row['history'], row['branches'])] = row
        context_path = path.parent/'contexts'/(path.stem+'.json')
        if context_path.exists():
            context = load(context_path)
            quiet = bool(context['no_external_context_observed'])
        else:
            observation = path.parent/'timing-window-observations.json'
            rows = load(observation) if observation.exists() else []
            context = {'samples': len(rows), 'maximum_cuda_contexts':
                       max((r['cuda_contexts_observed'] for r in rows), default=None)}
            quiet = bool(rows and context['maximum_cuda_contexts'] == 1
                         and all(r['query_returncode'] == 0 for r in rows))
        for (history, branches), row in latest.items():
            modes = {}
            for mode in MODES:
                if mode not in row:
                    continue
                values = row[mode]
                gradient = values.get('first_unclipped_gradient_comparison')
                gate = bool(not values.get('oom') and gradient and passes(gradient)
                            and values.get('optimizer_update_close') and quiet
                            and values.get('no_contention_at_boundaries', kind != 'sharedstrong'))
                modes[mode] = {**values, 'accepted_training_cost': gate,
                               'gate_scope': 'original FP32 gradient and optimizer checks plus observed quiet window'}
            comparisons = {}
            shared = modes.get('shared_history', {})
            if shared.get('accepted_training_cost'):
                for mode, peer in modes.items():
                    if mode != 'shared_history' and peer.get('accepted_training_cost'):
                        comparisons[mode] = {
                            'student_update_time_reduction': 1-shared['median_update_s']/peer['median_update_s'],
                            'peak_allocated_reduction': 1-shared['peak_allocated_bytes']/peer['peak_allocated_bytes']}
            output['conditions'][f'{kind}:{history}:{branches}'] = {
                'history': history, 'branches': branches, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'context': context, 'modes': modes, 'accepted_comparisons': comparisons,
                'effective_supervised_targets_per_update': 4*branches,
                'logical_unique_input_positions': history+39*branches,
                'scope': 'Student update timing with separately cached teacher, not full online-teacher training.'}
    gradient_paths = set((records/'perfproof/370/gradients').glob('*.json'))
    gradient_paths.update((records/'perfproof/370').glob('shared-gradients*.json'))
    for path in sorted(gradient_paths):
        output['gradient_diagnostics'][path.stem] = load(path)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    emit(args.output, summarize(args.records))


if __name__ == '__main__':
    main()
