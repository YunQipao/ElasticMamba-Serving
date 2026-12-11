"""Family-paired complete-answer recall summaries for the corrected Phase12 bank."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
from .phase12_stats import bootstrap


def wilson(successes, count, alpha):
    z=NormalDist().inv_cdf(1-alpha/2);p=successes/count;d=1+z*z/count
    mid=(p+z*z/(2*count))/d
    half=z*((p*(1-p)+z*z/(4*count))/count)**.5/d
    return {'n':count,'correct':successes,'mean':p,'lo':mid-half,'hi':mid+half,'alpha':alpha}


def endpoints(arm):
    groups=defaultdict(dict)
    for row in arm['scores']:
        key=row['domain']+':'+row['condition']
        if row['id'] in groups[key]:raise ValueError('duplicate fact family endpoint')
        groups[key][row['id']]=row
    return groups


def contrast(left,right,alpha):
    a,b=endpoints(left),endpoints(right);rng=np.random.default_rng(121247);out={}
    if set(a)!=set(b):raise ValueError('functional endpoint mismatch')
    for key,rows in sorted(a.items()):
        if set(rows)!=set(b[key]):raise ValueError('fact-family mismatch')
        differences=[];outcomes=defaultdict(int)
        for identity,row in rows.items():
            peer=b[key][identity];x,y=int(row['correct']),int(peer['correct'])
            differences.append(x-y)
            outcomes['retained_correct']+=x*y;outcomes['reference_correct']+=y
            outcomes['new_error']+=(1-x)*y;outcomes['new_correct']+=x*(1-y)
        out[key]=bootstrap(differences,alpha,rng)
        out[key]['counts']=dict(outcomes);out[key]['noninferior_5pp']=out[key]['lo']>=-.05
    return out


def summarize(root):
    arms={}
    for path in sorted(root.glob('*.json')):
        for name,arm in json.loads(path.read_text()).items():
            if not isinstance(arm,dict) or 'scores' not in arm:continue
            if arm.get('seed')!=12047 or not arm.get('label_load_orthogonal'):raise ValueError('not corrected confirmation')
            if name in arms:raise ValueError('duplicate functional arm')
            arms[name]=arm
    result={};comparisons={}
    for name,arm in arms.items():
        e=endpoints(arm);summary={}
        for key,rows in sorted(e.items()):
            s=wilson(sum(int(r['correct']) for r in rows.values()),len(rows),.05/6)
            if all('no_history_matches_original_answer' in r for r in rows.values()):
                s['no_history_answer_match']=float(np.mean([r['no_history_matches_original_answer'] for r in rows.values()]))
                s['unrelated_history_answer_match']=float(np.mean([r['unrelated_history_matches_original_answer'] for r in rows.values()]))
            summary[key]=s
        result[name]={'layout':arm['layout'],'checkpoint_sha256':arm['checkpoint_sha256'],'endpoints':summary}
        peers={}
        for label,candidate in [('original_full','original'),('matched_bass',name.replace('-native','-bass')),('matched_full',name.replace('-native','-full')),('ordinary_R0',name.replace('BAL-','R0-',1))]:
            if candidate in arms and candidate!=name:peers[label]=candidate
        for label,candidate in peers.items():
            alpha=.05/18 if name.startswith('BAL-') and label=='ordinary_R0' else .05/6
            comparisons[name+'__'+label]={'reference':candidate,'alpha':alpha,'endpoints':contrast(arm,arms[candidate],alpha)}
    return {'arms':result,'comparisons':comparisons,'scope':'New12047 confirmation only;128 independent fact families/task, near/far paired. Three R0/BAL layout contrasts use18-endpoint family; other named contrasts have separately labeled six-endpoint intervals, not one global family. No claim of every cross-recipe difference being familywise significant.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(summarize(a.records),indent=2)+'\n')


if __name__=='__main__':main()
