"""Fixed-family complete-answer replay comparisons and history-use controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np
from .phase12_stats import bootstrap
from .phase12_memory_stats import contrast


def wilson(k,n,alpha):
    z=NormalDist().inv_cdf(1-alpha/2);p=k/n;d=1+z*z/n
    mid=(p+z*z/(2*n))/d;half=z*((p*(1-p)/n+z*z/(4*n*n))**.5)/d
    return {'n':n,'correct':k,'mean':p,'lo':mid-half,'hi':mid+half,'alpha':alpha}


def endpoints(arm):
    buckets=defaultdict(dict)
    for r in arm['scores']:
        key=r['domain']+':'+r['condition']
        if r['id'] in buckets[key]:raise ValueError('repeated family within endpoint')
        buckets[key][r['id']]=r
    if set(buckets)!={d+':'+t for d in ('color','number','relation') for t in ('near','far')}:raise ValueError('missing endpoint')
    if any(len(v)!=128 for v in buckets.values()):raise ValueError('confirmation requires128 families/task')
    return buckets


def compare(left,right,alpha):
    a,b=endpoints(left),endpoints(right)
    for key in a:
        if a[key].keys()!=b[key].keys():raise ValueError('unpaired families')
    out=contrast(left,right,alpha)
    for row in out.values():row.update(row['counts'])
    return out


def summarize(root):
    arms={}
    for path in sorted((root/'confirmation').glob('*.json')):
        for name,arm in json.loads(path.read_text()).items():
            if name in arms:raise ValueError('duplicate arm '+name)
            if arm.get('seed')!=12047 or not arm.get('label_load_orthogonal') or not arm.get('controls'):raise ValueError('not frozen orthogonal control bank')
            endpoints(arm);arms[name]=arm
    summaries={}
    for name,a in arms.items():
        result={};rng=np.random.default_rng(121215)
        for key,rows in endpoints(a).items():
            v=wilson(sum(int(r['correct']) for r in rows.values()),len(rows),.05/6)
            v['above_chance_25pp']=v['lo']>.25
            for field in ('no_history','unrelated_history'):
                values=[int(r['correct'])-int(r[field+'_matches_original_answer']) for r in rows.values()]
                v[field+'_answer_match']=float(np.mean([r[field+'_matches_original_answer'] for r in rows.values()]))
                v['correct_minus_'+field]=bootstrap(values,.05/6,rng)
            if 'original' in arms:
                reference=endpoints(arms['original'])[key]
                if reference.keys()!=rows.keys():raise ValueError('original fact-family mismatch')
                retained=sum(int(row['correct'] and reference[i]['correct']) for i,row in rows.items())
                denominator=sum(int(row['correct']) for row in reference.values())
                v['original_full_conditional']={'reference_correct':denominator,'retained_correct':retained,
                    'retention_fraction':retained/denominator if denominator else None,
                    'new_error':sum(int(not row['correct'] and reference[i]['correct']) for i,row in rows.items()),
                    'new_correct':sum(int(row['correct'] and not reference[i]['correct']) for i,row in rows.items())}
            result[key]=v
        summaries[name]={'layout':a['layout'],'checkpoint_sha256':a['checkpoint_sha256'],'endpoints':result}
    primary={};secondary={}
    for layout in ('native96','bass96','full96'):
        left=f'BAL-{layout}-12107-680';right=f'R0-{layout}-12107-680'
        if left in arms and right in arms:primary[left+'__minus__'+right]=compare(arms[left],arms[right],.05/18)
    for left,right in [('BAL-native96-12107-680','BAL-bass96-12107-680'),('BAL-native96-12107-680','BAL-full96-12107-680'),('P10-native64-11101-ordinary-2732','P10-bass64-11101-ordinary-2732'),('P10-native64-11101-ordinary-2732','P10-full64-11101-ordinary-2732')]:
        if left in arms and right in arms:secondary[left+'__minus__'+right]=compare(arms[left],arms[right],.05/6)
    development={}
    for p in sorted((root/'development').glob('*.json')):
        for name,a in json.loads(p.read_text()).items():
            b=defaultdict(list)
            for r in a['scores']:b[r['domain']+':'+r['condition']].append(int(r['correct']))
            development[name]={k:{'families':len(v),'accuracy':float(np.mean(v))} for k,v in b.items()}
    return {'arms':summaries,'primary_balanced_minus_R0':primary,'secondary':secondary,'development':development,
            'scope':'128 independent families/task; near/far reuse families and are not independent replications. Fixed18-contrast primary replay family; separate six-endpoint reference/control intervals. Ordinary replay is prior art. Chance acceptance alone does not rule out first/majority-fact priors.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.records),indent=2)+'\n')

if __name__=='__main__':main()
