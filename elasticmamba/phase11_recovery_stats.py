"""Document/fact-family paired summaries of the frozen recovery experiments."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .phase5_evaluation import emit
from .phase9_stats import datum, history_pairs, interval, load, qa_pairs


def peers(name, available):
    candidates = {'fixed_full': 'fixed-full'}
    for label, old, new in (('matched_full', '-native', '-full'),
                            ('matched_full', '-bass', '-full'),
                            ('matched_bass', '-native', '-bass')):
        if old in name:
            candidates[label] = name.replace(old, new)
    recipe, _, rest = name.partition('-')
    for candidate in ('A', 'B', 'P05', 'P10', 'R0'):
        if recipe != candidate:
            candidates['recipe_' + candidate] = candidate + '-' + rest
    return {label: value for label, value in candidates.items()
            if value in available and value != name}


def memory(path):
    raw = load(path)
    output = {}
    for name, arm in raw.items():
        rows = arm['scores']
        lookups = {label: {(r['id'], r['condition']): r for r in raw[ref]['scores']}
                   for label, ref in peers(name, raw).items()}
        groups = defaultdict(lambda: defaultdict(list))
        outcomes = defaultdict(lambda: defaultdict(int))
        for row in rows:
            distance, load_level, lifecycle = row['condition'].split(':')
            # Loads share a fact family; average within it before bootstrapping.
            for group in (f"{row['domain']}:{distance}:{lifecycle}",
                          f"{row['domain']}:{distance}:load{load_level}:{lifecycle}"):
                groups[group + ':accuracy'][row['id']].append(float(row['correct']))
                for label, lookup in lookups.items():
                    ref = lookup[(row['id'], row['condition'])]
                    a, b = bool(row['correct']), bool(ref['correct'])
                    groups[group + ':' + label][row['id']].append(int(a)-int(b))
                    key = group + ':' + label
                    outcomes[key]['retained_correct'] += int(a and b)
                    outcomes[key]['new_correct'] += int(a and not b)
                    outcomes[key]['new_error'] += int(not a and b)
                    outcomes[key]['reference_correct'] += int(b)
                    outcomes[key]['observations'] += 1
        estimates = {}
        rng = np.random.default_rng(111096)
        load_rng = np.random.default_rng(111097)
        for label, units in sorted(groups.items()):
            estimates[label] = interval([np.mean(v) for v in units.values()], load_rng if ':load' in label else rng,
                                        .05/(12 if ':load' in label else 6))
        output[name] = {'layout': arm['layout'], 'checkpoint_sha256': arm['checkpoint_sha256'],
                        'family_intervals': estimates, 'outcome_counts': dict(outcomes),
                        'scope': 'six independent-request domain/distance endpoints per comparison; sequential-gold endpoints secondary; loads clustered within fact family; no across-recipe confirmation claim'}
    if 'fixed-full' in output:
        reference = output['fixed-full']['family_intervals']
        keys = [key.removesuffix(':accuracy') for key in reference
                if key.endswith(':independent:accuracy') and ':load' not in key]
        for name, arm in output.items():
            arm['general_memory_gate'] = {
                key: {'original_full_above_chance': reference[key+':accuracy']['lo'] > .25,
                      'difference_pass': name == 'fixed-full' or arm['family_intervals'].get(key+':fixed_full', {}).get('lo', -1) >= -.05}
                for key in keys}
    return output


def memory_interactions(path):
    raw = load(path)
    results = {}
    for name in raw:
        recipe, _, rest = name.partition('-')
        if recipe not in ('P05', 'P10', 'R05') or '-native' not in name:
            continue
        baseline = 'R0' if recipe == 'R05' else 'B'
        ordinary = baseline+'-'+rest
        for peer in ('full', 'bass'):
            trained_ref = name.replace('-native', '-'+peer)
            ordinary_ref = ordinary.replace('-native', '-'+peer)
            names = (name, ordinary, trained_ref, ordinary_ref)
            if not all(value in raw for value in names):
                continue
            lookups = [{(r['id'], r['condition']): r for r in raw[value]['scores']} for value in names]
            if not all(set(lookup) == set(lookups[0]) for lookup in lookups):
                raise ValueError('interaction requires identical fact families and conditions')
            groups = defaultdict(lambda: defaultdict(list))
            for key, row in lookups[0].items():
                distance, load_level, lifecycle = row['condition'].split(':')
                values = [int(lookup[key]['correct']) for lookup in lookups]
                delta = values[0]-values[1]-values[2]+values[3]
                for label in (f"{row['domain']}:{distance}:{lifecycle}",
                              f"{row['domain']}:{distance}:load{load_level}:{lifecycle}"):
                    groups[label][row['id']].append(delta)
            rng = np.random.default_rng(111311)
            load_rng = np.random.default_rng(111312)
            results[name+'-interaction-'+peer] = {
                'contrast': list(names), 'definition': '(native replay − native control) − (peer replay − peer control)',
                'family_intervals': {label: interval([np.mean(v) for v in units.values()], load_rng if ':load' in label else rng,
                                                    .05/(12 if ':load' in label else 6))
                                     for label, units in sorted(groups.items())},
                'scope': 'secondary matched interaction; six independent-request endpoints per contrast; sequential endpoints separate'}
    return results


def quality(directory):
    raw = {p.name.removesuffix('-quality.json'): load(p) for p in directory.glob('*-quality.json')}
    output = {}
    for name, arm in raw.items():
        comparisons = {}
        for label, ref in peers(name, raw).items():
            pair = [(arm, raw[ref])]
            rng = np.random.default_rng(111192)
            comparisons[label] = {split: {metric: qa_pairs(pair, split, metric, rng, .05/2)
                                          for metric in ('rank_correct', 'open_em', 'open_f1',
                                                         'evidence_none', 'evidence_other', 'counterfactual_flip')}
                                  for split in ('blind', 'validation')
                                  if split in arm['scores']['scores']}
            comparisons[label]['historical'] = {role: history_pairs(pair, role, rng, .05/6)
                                                 for role in ('language', 'lambada', 'unseen')}
        output[name] = {'summary': arm['scores']['summary'], 'comparisons': comparisons}
    return output


def training_accounting(metadata):
    """Count a trajectory once, retaining separately restarted screening runs."""
    latest, matches = {}, defaultdict(list)
    for path, row in metadata.items():
        parent = str(Path(path).parent)
        key = (parent, row['recipe'], row['layout'], row['seed'], row['objective'])
        if key not in latest or row['step'] > latest[key]['metadata']['step']:
            latest[key] = {'source': path, 'metadata': row}
        extent = ''.join(c for c in row['layout'] if c.isdigit())
        group = (parent, row['recipe'], row['seed'], row['step'], row['objective'], extent)
        matches[group].append((path, row))
    totals = Counter()
    for value in latest.values():
        totals.update(value['metadata']['counts'])
    checks = []
    for key, rows in sorted(matches.items()):
        if len(rows) < 2:
            continue
        checks.append({'group': list(key), 'sources': [p for p, _ in rows],
                       'counts_equal': all(r['counts'] == rows[0][1]['counts'] for _, r in rows),
                       'schedule_sha_equal': len({r['schedule_sha256'] for _, r in rows}) == 1,
                       'trainable_parameters_equal': len({r['trainable_parameters'] for _, r in rows}) == 1})
    return {'trajectories_at_latest_saved_step': list(latest.values()),
            'checkpointed_supervision_counts': dict(totals), 'within_recipe_checks': checks,
            'all_observed_within_recipe_checks_pass': all(all(r[k] for k in (
                'counts_equal', 'schedule_sha_equal', 'trainable_parameters_equal')) for r in checks),
            'scope': 'Highest saved step per output-directory/recipe/layout/seed/objective; separate restarted jobs count separately. Running steps after the latest artifact and interrupted runs without artifacts are not reconstructed. Teacher-forward time is a component of training elapsed time, not an additional process clock. Different jobs may overlap on the same device; runtime comparisons require their contention records. Count fields use different denominators and are not all summable. Training wall_s starts after model/optimizer construction; process clocks additionally include startup. Teacher_s is a synchronized host-section measurement, not exclusive device-kernel time. Equal supervised positions do not imply equal input/teacher compute.'}


def process_ledger(root):
    result = {}
    for path in sorted(root.glob('*/run-status.json')):
        raw = load(path)
        starts, complete, unmatched = {}, [], []
        stopped = False
        for event in raw['events']:
            if len(event) >= 3 and event[0] == 'START':
                starts[event[1]] = event[2]
            elif len(event) >= 4 and event[0] == 'END':
                start = starts.pop(event[1], None)
                if start:
                    seconds = (datetime.fromisoformat(event[3].replace('Z', '+00:00'))
                               - datetime.fromisoformat(start.replace('Z', '+00:00'))).total_seconds()
                    complete.append({'stage': event[1], 'exit_code': int(event[2]), 'process_wall_s': seconds})
                else:
                    unmatched.append(event)
            elif event and event[0].startswith('STOPPED_'):
                stopped = True
        interrupted = []
        if stopped and raw.get('last_status_epoch'):
            for stage, start in starts.items():
                elapsed = raw['last_status_epoch'] - datetime.fromisoformat(start.replace('Z', '+00:00')).timestamp()
                interrupted.append({'stage': stage, 'approximate_process_wall_s': elapsed,
                                    'end_source': 'stopped-status append modification time'})
        result[path.parent.name] = {'completed': complete, 'running_starts': starts,
                                    'interrupted': interrupted,
                                    'unmatched_end': unmatched,
                                    'completed_process_hours': sum(r['process_wall_s'] for r in complete)/3600,
                                    'interrupted_process_hours': sum(r['approximate_process_wall_s'] for r in interrupted)/3600,
                                    'scope': 'elapsed experiment subprocess time including contention and CPU work; not exclusive GPU hours; admission waits excluded'}
    return result


def state64_family(records):
    results = {}
    cohorts = ((records/'qaeval/370/spectrum', ('B', 'P10'), '11101-ordinary-680'),
               (records/'perfproof/370/answer-quality/rank64', ('R0', 'R05'), '11103-680'))
    for directory, recipes, suffix in cohorts:
        raw = {p.name.removesuffix('-quality.json'): load(p) for p in directory.glob('*-quality.json')}
        floor = {}
        if 'fixed-full' in raw:
            values = defaultdict(lambda: defaultdict(list))
            for row in raw['fixed-full']['scores']['scores']['blind']:
                values[row['source']][row['cluster']].append(float(datum(row, 'rank_correct')))
            rng = np.random.default_rng(111601)
            floor = {source: interval([np.mean(v) for v in units.values()], rng, .05/2)
                     for source, units in sorted(values.items())}
        for recipe in recipes:
            name = f'{recipe}-native64-{suffix}'
            peers = [name.replace('-native64', '-'+family+'64') for family in ('bass', 'full')]
            entry = {'name': name, 'cohort': str(directory.relative_to(records)),
                     'original_full_chance_checks': floor, 'status': 'UNTESTED',
                     'scope': 'predeclared secondary complete-answer ranking; sixteen-contrast family; no open-answer or general-memory equivalence'}
            if name in raw and all(peer in raw for peer in peers):
                rng = np.random.default_rng(111617)
                comparisons = {peer: qa_pairs([(raw[name], raw[peer])], 'blind', 'rank_correct', rng, .05/16)
                               for peer in peers}
                capable = bool(floor) and all(row['lo'] > .25 for row in floor.values())
                passed = capable and all(row['lo'] >= -.05 for compare in comparisons.values()
                                         for source, row in compare.items() if source != 'macro')
                entry.update(status='PASS' if passed else 'NOT_CONFIRMED', comparisons=comparisons,
                             task_quality_gate_pass=passed,
                             inferiority_beyond_margin=any(row['hi'] < -.05 for compare in comparisons.values()
                                                          for source, row in compare.items() if source != 'macro'),
                             checkpoint_sha256=raw[name]['checkpoint_sha256'])
            results[name] = entry
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = {'memory': {}, 'quality': {}, 'training': {}, 'process_ledger': process_ledger(args.records),
              'state64_secondary_family': state64_family(args.records)}
    for root in sorted(args.records.glob('*/370')):
        for path in sorted(root.rglob('*recall.json')):
            output['memory'][str(path.relative_to(args.records))] = {
                'role': 'calibration' if 'development' in path.parts else 'confirmation',
                'arms': memory(path), 'interactions': memory_interactions(path)}
    for kind in ('recovery', 'capacity', 'answer', 'ghost', 'qaeval', 'ghostqa', 'baselines', 'perfproof', 'answerfinal'):
        root = args.records/kind/'370'
        for path in sorted(root.rglob('*-training.json')):
            output['training'][str(path.relative_to(args.records))] = load(path)
        for path in sorted({p.parent for p in root.rglob('*-quality.json')}):
            output['quality'][str(path.relative_to(args.records))] = quality(path)
    output['training_accounting'] = training_accounting(output['training'])
    emit(args.output, output)


if __name__ == '__main__':
    main()
