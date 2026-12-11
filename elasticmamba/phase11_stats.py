"""Frozen paired Phase 11 confirmation and checkpoint-bound resources."""
import argparse
from collections import defaultdict
from pathlib import Path
from math import ceil
from statistics import NormalDist

import numpy as np

from .phase5_evaluation import emit
from .phase9_stats import datum, load, qa_pairs, history_pairs
from .phase10_stats import summarize_resource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.records/'core/370'
    scores={p.name.removesuffix('-quality.json'):load(p) for p in (root/'quality').glob('*-quality.json')}
    native='B-native96-10101-ordinary-2732'
    result={'confirmation':{},'arms':{n:r['scores']['summary'] for n,r in scores.items()},
            'performance':summarize_resource(root/'perf'),'training':{}}
    for peer in ('B-bass96-10101-ordinary-2732','B-full96-10101-ordinary-2732'):
        if native not in scores or peer not in scores:continue
        rng=np.random.default_rng(117021)
        pair=[(scores[native],scores[peer])]
        stats={m:qa_pairs(pair,'blind',m,rng,.05/4 if m=='rank_correct' else .05)
               for m in ('rank_correct','open_em','open_f1','evidence_none','evidence_other','counterfactual_flip')}
        a=scores[native]['scores']['scores']['blind']
        b={r['id']:r for r in scores[peer]['scores']['scores']['blind']}
        outcomes=defaultdict(lambda:defaultdict(int))
        for row in a:
            x,y=bool(datum(row,'rank_correct')),bool(datum(b[row['id']],'rank_correct'))
            outcomes[row['source']]['retained_correct']+=int(x and y)
            outcomes[row['source']]['new_error']+=int(not x and y)
            outcomes[row['source']]['new_correct']+=int(x and not y)
            outcomes[row['source']]['n']+=1
        planning = {}
        z = NormalDist().inv_cdf(1-.05/8) + NormalDist().inv_cdf(.8)
        for domain, counts in outcomes.items():
            discordance = (counts['new_error']+counts['new_correct'])/counts['n']
            delta = (counts['new_correct']-counts['new_error'])/counts['n']
            variance = discordance-delta*delta
            planning[domain] = {'paired_discordance':discordance,
                                'n_for_80pct_power_if_true_delta_zero':ceil(z*z*variance/.05**2),
                                'n_for_80pct_power_if_true_delta_minus2pp':ceil(z*z*variance/.03**2),
                                'scope':'normal planning approximation using observed paired variance; not a posthoc proof of equivalence'}
        result['confirmation'][peer]={'metrics':stats,'paired_outcomes':dict(outcomes),'planning':planning}
    for path in sorted((args.records/'recovery/370').rglob('*-training.json')):
        result['training'][str(path.relative_to(args.records/'recovery/370'))]=load(path)
    original_path = args.records/'perfproof/370/reference/fixed-full-quality.json'
    if original_path.exists():
        original = load(original_path)
        result['historical_diagnostics'] = {}
        for name, arm in {**scores, 'original-full': original}.items():
            raw = arm['scores'].get('historical', {})
            result['historical_diagnostics'][name] = {
                'counts': {role: {'observations': len(raw.get(role, [])),
                                 'correct': sum(bool(row['correct']) for row in raw.get(role, []))
                                 if role == 'lambada' else None}
                           for role in ('language', 'lambada')},
                'versus_original': {role: history_pairs([(arm, original)], role,
                                                        np.random.default_rng(1111902), .05/6)
                                     for role in ('language', 'lambada')},
                'scope': 'Historical diagnostic bank, not new language confirmation; '
                         'six-contrast correction for three primary arms by two endpoints; '
                         'language paired at source clusters, LAMBADA at document IDs.'}
    result['secondary_baselines'] = {}
    for kind in ('ghostqa', 'quant'):
        for path in sorted((args.records/kind/'370').rglob('*-quality.json')):
            arm = load(path)
            rng = np.random.default_rng(111409)
            result['secondary_baselines'][arm['name']] = {
                'summary': arm['scores']['summary'],
                'comparisons': {name: {metric: qa_pairs([(arm, ref)], 'blind', metric, rng,
                                                       .05/6 if metric == 'rank_correct' else .05)
                                       for metric in ('rank_correct', 'open_em', 'open_f1')}
                                for name, ref in sorted(scores.items())},
                'scope': 'secondary baseline family, three primary references across two ranking domains; primary four-test result unchanged; official quantization is unmatched pretraining'}
    emit(args.output,result)


if __name__=='__main__':main()
