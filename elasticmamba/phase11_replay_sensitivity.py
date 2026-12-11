"""Conservative, post-hoc family sensitivity for the frozen answer-replay matrix.

This supplements, and never replaces, the original six-endpoint intervals.
"""
import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .phase11_recovery_stats import peers


def collect(raw):
    groups = {}
    for name,arm in raw.items():
     for label,ref in peers(name,raw).items():
      lookup={(r['id'],r['condition']):r for r in raw[ref]['scores']}
      by=defaultdict(lambda:defaultdict(list))
      for row in arm['scores']:
       distance,load,life=row['condition'].split(':')
       if life!='independent':continue
       by[row['domain']+':'+distance][row['id']].append(int(row['correct'])-int(lookup[(row['id'],row['condition'])]['correct']))
      for group,units in by.items():groups[name+':'+label+':'+group]=[np.mean(v) for _,v in sorted(units.items())]
    for peer in ['full','bass']:
     names=['R05-native96-11103-680','R0-native96-11103-680',f'R05-{peer}96-11103-680',f'R0-{peer}96-11103-680']
     maps=[{(r['id'],r['condition']):r for r in raw[n]['scores']} for n in names]
     by=defaultdict(lambda:defaultdict(list))
     for key,row in maps[0].items():
      distance,load,life=row['condition'].split(':')
      if life!='independent':continue
      values=[int(m[key]['correct']) for m in maps]
      by[row['domain']+':'+distance][row['id']].append(values[0]-values[1]-values[2]+values[3])
     for group,units in by.items():groups['interaction-'+peer+':'+group]=[np.mean(v) for _,v in sorted(units.items())]
    return groups


def sensitivity(raw, replicates=1_000_000, seed=1110102):
    groups = collect(raw)
    if not groups or replicates < 200_000:
        raise ValueError('use a complete matrix and enough replicates for the extreme family tails')
    keys = sorted(groups)
    alpha = .05/len(keys)
    estimates = {}
    rng = np.random.default_rng(seed)
    # Align hashed fact-family order, and jointly resample every contrast and
    # distance within a domain. Loads were already averaged within each family.
    for domain in ('color', 'number', 'relation'):
        current = [k for k in keys if ':'+domain+':' in k]
        matrix = np.asarray([groups[k] for k in current], dtype=float).T
        count = matrix.shape[0]
        means = np.empty((replicates, len(current)))
        for begin in range(0, replicates, 10_000):
            end = min(begin+10_000, replicates)
            frequencies = rng.multinomial(count, np.full(count, 1/count), size=end-begin)
            means[begin:end] = frequencies @ matrix / count
        for i, key in enumerate(current):
            lo, hi = np.quantile(means[:, i], [alpha/2, 1-alpha/2])
            estimates[key] = {'clusters': count, 'mean': float(matrix[:, i].mean()),
                              'lo': float(lo), 'hi': float(hi)}
    return {'scope': 'Post-hoc conservative sensitivity over every named independent-request paired contrast and matched interaction in the six-arm answer-replay matrix; no selection by sign. Not a replacement for frozen per-contrast six-endpoint intervals or any original gate. Sequential/load-specific exploratory endpoints excluded.',
            'comparisons': len(keys), 'family_alpha': .05, 'bootstrap_replicates': replicates,
            'seed': seed, 'expected_resamples_per_tail': replicates*alpha/2,
            'results': estimates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recall', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=1_000_000)
    args = parser.parse_args()
    output = sensitivity(json.loads(args.recall.read_text()), args.replicates)
    output['input_recall_sha256'] = hashlib.sha256(args.recall.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(output, indent=2)+'\n')
    print('Sensitivity comparisons:', output['comparisons'], 'resamples:', output['bootstrap_replicates'])


if __name__ == '__main__':
    main()
