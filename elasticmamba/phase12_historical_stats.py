"""Aggregate inherited language/LAMBADA diagnostics without publishing case IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .phase9_stats import history_pairs
from .phase12_replay_quality_stats import historical_summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--primary',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    original=json.loads(a.original.read_text());arms={}
    for folder in (a.primary,a.replay):
        for path in folder.rglob('*-quality.json'):
            arm=json.loads(path.read_text())
            if not arm['scores'].get('historical'):continue
            if arm['name'] in arms:raise ValueError('duplicate diagnostic checkpoint')
            arms[arm['name']]=arm
    alpha=.05/(2*len(arms)) if arms else .05
    values={}
    for name,arm in sorted(arms.items()):
        values[name]={'checkpoint_sha256':arm['checkpoint_sha256'],'counts_and_means':historical_summary(arm['scores']['historical']),
                      'versus_original':{role:history_pairs([(arm,original)],role,np.random.default_rng(121222),alpha) for role in ('language','lambada')}}
    result={'arms':values,'original':historical_summary(original['scores']['historical']),
            'original_numeric_source_sha256':hashlib.sha256(a.original.read_bytes()).hexdigest(),'diagnostic_alpha':alpha,
            'scope':'Historical64 SQuAD paragraph segments from23 article clusters and192 fixed LAMBADA documents; not new general language confirmation or held-out book perplexity. Paired IDs verified locally; only aggregate counts/cluster means/10000-resample differences exported. Separately labeled conservative diagnostic family; no primary model selection or deployment equivalence inferred.'}
    a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
