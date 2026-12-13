"""Derive bounded replay costs from validated numerical exports, never raw logs."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm(path, ordinary_teacher_positions=456960):
    r = json.loads(path.read_text())
    c, cache, gate = r['counts'], r['cache'], r['cache_gate']
    assert gate['passed'] and r['trainable_parameters'] == 9483264
    assert c['supervised'] == c['shared_language'] + sum(
        v for k, v in c.items() if k.startswith(('retention:', 'squad:')))
    assert c['student_forwards'] == r['step'] * 4
    mode = r.get('teacher_mode', 'cache')
    # Counter serializes no entry for zero misses in a wholly warm shared cache.
    actual = c['natural_teacher_padded_positions'] + c.get('fresh_memory_teacher_padded_positions', 0) + cache['actual'].get('teacher_positions', 0) + gate['fresh_teacher_positions']
    cold = actual if mode == 'fresh' else c['natural_teacher_padded_positions'] + cache['cold_equivalent']['teacher_positions'] + gate['fresh_teacher_positions']
    actual_forwards = c['natural_teacher_forwards'] + c.get('fresh_memory_teacher_forwards', 0) + cache['actual'].get('teacher_forwards', 0) + gate['fresh_teacher_forwards']
    cold_forwards = actual_forwards if mode == 'fresh' else c['natural_teacher_forwards'] + cache['cold_equivalent']['teacher_forwards'] + gate['fresh_teacher_forwards']
    return {
        'policy': r['policy'], 'layout': r['layout'], 'seed': r['seed'], 'step': r['step'],
        'checkpoint_sha256': r['checkpoint_sha256'], 'schedule_sha256': r['schedule_sha256'],
        'allocation_sha256': r['allocation_sha256'], 'order_sha256': r['order_sha256'],
        'source_numeric_sha256': digest(path), 'counts': c, 'cache': cache, 'cache_gate': gate,
        'teacher_actual_positions_including_gate': actual,
        'teacher_cold_equivalent_positions_including_gate': cold,
        'teacher_cold_to_ordinary_B680_ratio': cold / ordinary_teacher_positions if r['step'] == 680 else None,
        'teacher_actual_forwards_including_gate': actual_forwards,
        'teacher_cold_forwards_including_gate': cold_forwards,
        'student_validation_extra_padded_positions': 2 * gate['fresh_teacher_positions'],
        'student_validation_extra_forward_backward_pairs': 2,
        'student_s': r['student_s'], 'natural_teacher_s': r['natural_teacher_s'],
        'fresh_memory_teacher_s': r.get('fresh_memory_teacher_s', 0),
        'training_loop_s': r['training_loop_s'], 'wall_s': r['wall_s'],
        'trainable_parameters': r['trainable_parameters'],
        'peak_training_bytes': r['peak_training_bytes'],
        'pretraining_peak_bytes': r['pretraining_peak_bytes'],
        'minimum_observed_free_MiB': r['minimum_observed_free_MiB'],
        'teacher_mode': mode,
        'scope': 'Final report includes prior 84-step prefix; never add prefix counters again. Cold-equivalent per-arm construction and actual shared-cache costs are separate. Wall includes contention; student_s includes synchronized update sections, not exclusive GPU time.'
    }


def duration(status):
    active, seconds, completed, failed = {}, 0., 0, 0
    stage_start = None
    for line in status:
        parts = line.split()
        if parts[0] == 'START':
            stage_start = datetime.fromisoformat(parts[1].replace('Z', '+00:00'))
        if parts[0] == 'ARM_START':
            active[parts[1]] = datetime.fromisoformat(parts[2].replace('Z', '+00:00'))
        if parts[0] == 'ARM_END':
            start = active.pop(parts[1])
            end = datetime.fromisoformat(parts[3].replace('Z', '+00:00'))
            seconds += (end-start).total_seconds()
            completed += int(parts[2] == '0')
            failed += int(parts[2] != '0')
    # The read-only cache audit has exactly one GPU process and no ARM records.
    if not completed and not failed and stage_start:
        ends = [s for s in status if s.startswith('FINISHED ')]
        if ends:
            seconds = (datetime.fromisoformat(ends[-1].split()[1].replace('Z', '+00:00'))-stage_start).total_seconds()
            completed = 1
    return {'designated_process_s': seconds, 'completed_processes': completed,
            'failed_processes': failed, 'active_processes': len(active),
            'finished': any(s.startswith('FINISHED ') for s in status)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = {'training': {}, 'cost_probe': {}}
    for path in sorted((a.records/'training').glob('*/*-680-training.json')):
        value = arm(path)
        result['training'][value['policy']+'-'+value['layout']] = value
    for case in ('fresh', 'cold', 'warm'):
        paths = list((a.records/'cost-probe'/case/'RANDOM-native96').glob('*-84-training.json'))
        if paths:
            assert len(paths) == 1
            result['cost_probe'][case] = arm(paths[0])
    # Policies deliberately choose different memory examples. Layouts within
    # each policy must share a schedule; policy hashes need not be identical.
    for policy in ('RANDOM', 'DEFICIT'):
        schedules = {r['schedule_sha256'] for r in result['training'].values() if r['policy'] == policy}
        assert len(schedules) <= 1
    manifest = json.loads(a.manifest.read_text())
    result['execution'] = {stage: duration(status) for stage, status in manifest['statuses'].items()}
    result['designated_process_hours'] = sum(x['designated_process_s'] for x in result['execution'].values()) / 3600
    result['resource_observations'] = manifest['resources']
    result['safe_export_manifest_sha256'] = digest(a.manifest)
    result['safe_export_files'] = len(manifest['files'])
    result['rejected_exports'] = len(manifest['rejected_files'])
    result['scope'] = 'GPU-designated process wall counts simultaneous jobs separately and excludes CPU admission waits; it is not GPU-exclusive busy time. Anonymous free-memory samples are not proof of external-user health. Cache audit and three resource probes are paid separately. No inference speed is attached to these new quality checkpoints.'
    audit = a.records/'cache-audit/cache-audit.json'
    if audit.exists():
        result['all_cache_audit'] = json.loads(audit.read_text())
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'training_arms': len(result['training']), 'cost_probe_arms': len(result['cost_probe']), 'completed_designated_hours': result['designated_process_hours']}))


if __name__ == '__main__':
    main()
