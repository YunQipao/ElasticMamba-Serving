"""Fixed128-article supplementary replay QA; never select recovery endpoints."""
import argparse
import json
from collections import defaultdict
import numpy as np
from pathlib import Path
from .phase12_stats import pairs

FIXTURE='73561140549577fec1cda035dddf550f8814a10008e51a11c201e5e253626f83'


def historical_summary(raw):
    result={}
    for role,rows in (raw or {}).items():
        if not rows:continue
        groups=defaultdict(list)
        for i,row in enumerate(rows):
            key=row.get('cluster',row.get('family',row.get('document_sha256',str(i))))
            field='correct' if 'correct' in row else 'nll'
            groups[key].append(float(row[field]))
        field='correct' if 'correct' in rows[0] else 'nll'
        result[role]={'observations':len(rows),'clusters':len(groups),'metric':field,
                      'mean_cluster_value':float(np.mean([np.mean(v) for v in groups.values()])),
                      'mean_observation_value':float(np.mean([float(r[field]) for r in rows]))}
        if field=='correct':result[role]['correct']=sum(bool(r[field]) for r in rows)
    return result


def summarize(root):
    arms={}
    for p in sorted(root.glob('*-quality.json')):
        a=json.loads(p.read_text())
        if a['fixture_sha256']!=FIXTURE:raise ValueError('wrong secondary fixture')
        rows=a['scores']['scores']['blind']
        if len({r['cluster'] for r in rows})!=128 or sorted(sum(r['source']==d for r in rows) for d in ('naturalquestions','triviaqa'))!=[64,64]:raise ValueError('not frozen64 articles/domain')
        if a['name'] in arms:raise ValueError('duplicate checkpoint')
        arms[a['name']]=a
    contrasts={}
    for layout in ('native96','bass96','full96'):
        left='BAL-'+layout+'-12107-680';right='R0-'+layout+'-12107-680'
        if left in arms and right in arms:contrasts[left+'__minus__'+right]={k:pairs(arms[left],arms[right],k,.05/6) for k in ('rank_correct','open_em','open_f1','evidence_none','evidence_other','continuation_nll')}
    return {'contrasts':contrasts,'arms':{n:{'layout':a['layout'],'checkpoint_sha256':a['checkpoint_sha256'],'fixture_sha256':a['fixture_sha256'],'summary':a['scores']['summary'],'historical':historical_summary(a['scores'].get('historical'))} for n,a in arms.items()},
            'scope':'Fixed64 articles/domain, paired reused across models; separate six-contrast endpoint families. Historical R05 differs in seed, initialization and teacher cost; descriptive reference only. No new stopping, model selection or Full-equivalence claim.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.records),indent=2)+'\n')

if __name__=='__main__':main()
