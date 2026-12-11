"""Post-hoc article-cluster sensitivity; never replaces frozen confirmation."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .phase5_evaluation import emit
from .phase9_stats import datum, load


def estimate(left, right, mapping, eligible, metric, rng, draws=100000):
    peers = {r['id']: r for r in right['scores']['scores']['blind']}
    groups = defaultdict(list)
    for row in left['scores']['scores']['blind']:
        if row['source'] != 'naturalquestions' or row['id'] not in eligible:
            continue
        a, b = datum(row, metric), datum(peers[row['id']], metric)
        if a is not None and b is not None:
            groups[mapping[row['id']]].append(float(a)-float(b))
    # Equal weight per article, with paired questions averaged inside an article.
    x = np.asarray([np.mean(v) for _, v in sorted(groups.items())])
    if not x.size:
        return None
    samples = np.concatenate([x[rng.integers(x.size, size=(min(1000, draws-i), x.size))].mean(1)
                              for i in range(0, draws, 1000)])
    alpha = .05/4 if metric == 'rank_correct' else .05
    lo, hi = np.quantile(samples, [alpha/2, 1-alpha/2])
    return {'articles': int(x.size), 'scored_questions': sum(map(len, groups.values())),
            'mean': float(x.mean()), 'lo': float(lo), 'hi': float(hi),
            'alpha': alpha, 'draws': draws,
            'estimand': 'equal-article mean of within-article paired question differences'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quality-directory', type=Path, required=True)
    parser.add_argument('--article-map', type=Path, required=True)
    parser.add_argument('--new-article-ids', type=Path, required=True)
    parser.add_argument('--provenance-counts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    mapping, new_ids = load(args.article_map), set(load(args.new_article_ids))
    arms = {p.name.removesuffix('-quality.json'): load(p)
            for p in args.quality_directory.glob('*-quality.json')}
    native = arms['B-native96-10101-ordinary-2732']
    output = {'scope': 'Post-hoc metadata sensitivity, not a new confirmation or replacement gate. '
              'No model, sample, checkpoint or original primary result is changed. '
              'Wikipedia redirects and pretraining overlap remain unaudited; TriviaQA retains its frozen document proxy.',
              'provenance': load(args.provenance_counts), 'comparisons': {},
              'input_sha256': {key: hashlib.sha256(path.read_bytes()).hexdigest()
                               for key, path in [('article_map', args.article_map),
                                                 ('new_article_ids', args.new_article_ids),
                                                 ('provenance_counts', args.provenance_counts)]}}
    for peer in ('B-bass96-10101-ordinary-2732', 'B-full96-10101-ordinary-2732'):
        output['comparisons'][peer] = {
            cohort: {metric: estimate(native, arms[peer], mapping, eligible, metric,
                                      np.random.default_rng(111315))
                     for metric in ('rank_correct', 'open_em', 'open_f1')}
            for cohort, eligible in [('all_mapped_articles', set(mapping)),
                                     ('excluding_prior_evaluation_and_explicit_qa_training_articles', new_ids)]}
    emit(args.output, output)


if __name__ == '__main__':
    main()
