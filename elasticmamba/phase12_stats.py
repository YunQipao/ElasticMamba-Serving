"""Article-paired Phase12 summaries; keep seeds paired on the same article cohort."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import NormalDist
from math import ceil

import numpy as np


def bootstrap(values, alpha, rng, draws=100000):
    values=np.asarray(values,dtype=np.float64)
    if not len(values):return None
    means=np.concatenate([values[rng.integers(len(values),size=(min(5000,draws-i),len(values)))].mean(1)
                          for i in range(0,draws,5000)])
    lo,hi=np.quantile(means,[alpha/2,1-alpha/2])
    return {'n':len(values),'mean':float(values.mean()),'lo':float(lo),'hi':float(hi),'alpha':alpha,
            'resamples':draws,'unit':'canonical source article, one fixed question per article'}


def datum(row,metric):
    correct=row['scores']['correct']
    if metric in ('rank_correct','open_em','open_f1','first_correct'):return correct.get(metric)
    if metric=='evidence_none':return int(correct['rank_correct'])-int(row['scores']['none']['rank_correct'])
    if metric=='evidence_other':return int(correct['rank_correct'])-int(row['scores']['unrelated']['rank_correct'])
    if metric in ('counterfactual_flip','continuation_nll'):return row.get(metric)
    raise ValueError(metric)


def pairs(left,right,metric,alpha):
    a=left['scores']['scores']['blind'];b={r['id']:r for r in right['scores']['scores']['blind']}
    if set(b)!={r['id'] for r in a}:raise ValueError('comparison banks differ')
    buckets=defaultdict(list);outcomes=defaultdict(lambda:defaultdict(int))
    for row in a:
        peer=b[row['id']]
        if row['cluster']!=peer['cluster']:raise ValueError('article identities differ')
        x,y=datum(row,metric),datum(peer,metric)
        if x is None or y is None:continue
        buckets[row['source']].append(float(x)-float(y))
        if metric in ('rank_correct','open_em'):
            o=outcomes[row['source']];o['retained_correct']+=int(bool(x) and bool(y));o['new_error']+=int(not x and bool(y));o['new_correct']+=int(bool(x) and not y);o['n']+=1
    result={}
    rng=np.random.default_rng(121211)
    for source,d in sorted(buckets.items()):
        result[source]=bootstrap(d,alpha,rng)
        if metric=='rank_correct':
            variance=float(np.var(d));z=NormalDist().inv_cdf(1-alpha/2)+NormalDist().inv_cdf(.8)
            result[source]['noninferior_5pp']=result[source]['lo']>=-.05
            result[source]['planning_n80_true_zero']=ceil(z*z*variance/.05**2)
            result[source]['planning_n80_true_minus2pp']=ceil(z*z*variance/.03**2)
        result[source]['paired_outcomes']=dict(outcomes[source])
    if len(buckets)>1:
        macro=[]
        mrng=np.random.default_rng(121212)
        for values in [np.asarray(v) for _,v in sorted(buckets.items())]:
            macro.append(np.concatenate([values[mrng.integers(len(values),size=(min(5000,100000-i),len(values)))].mean(1)
                                         for i in range(0,100000,5000)]))
        distribution=np.stack(macro).mean(0);lo,hi=np.quantile(distribution,[alpha/2,1-alpha/2])
        result['macro']={'n':sum(map(len,buckets.values())),'mean':float(np.mean([np.mean(v) for v in buckets.values()])),
                         'lo':float(lo),'hi':float(hi),'alpha':alpha,'resamples':100000,
                         'unit':'stratified independent source articles, equal domain weights',
                         'weakest_domain_point_effect':min(float(np.mean(v)) for v in buckets.values()),
                         'weakest_domain_simultaneous_lower':min(r['lo'] for r in result.values())}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fixture-sha256',default='9313d0cbd32ba167004599482e58948210308dc74e90fb8a63915fbaf606a68b');a=p.parse_args()
    arms={}
    for path in sorted(a.records.rglob('*-quality.json')):
        x=json.loads(path.read_text())
        if 'blind' not in x.get('scores',{}).get('scores',{}):continue
        if x.get('fixture_sha256')!=a.fixture_sha256:raise ValueError('not the frozen primary article cohort')
        name=x['name']
        if name in arms:raise ValueError('duplicate quality arm '+name)
        rows=x['scores']['scores']['blind']
        if len({r['cluster'] for r in rows})!=len(rows):raise ValueError('not one case per actual article')
        if sorted([sum(r['source']==domain for r in rows) for domain in ('naturalquestions','triviaqa')])!=[320,320]:raise ValueError('not320 primary articles/domain')
        arms[name]=x
    primary={}
    for native,peers in {
        'B-native96-10101-ordinary-2732':['B-bass96-10101-ordinary-2732','B-full96-10101-ordinary-2732'],
        'B-native96-12101-2732':['B-bass96-12101-2732','B-full96-12101-2732','B-bass96e128-12101-2732'],
    }.items():
        for peer in peers:
            if native not in arms or peer not in arms:continue
            primary[native+'__minus__'+peer]={m:pairs(arms[native],arms[peer],m,.05/12)
                                            for m in ('rank_correct','open_em','open_f1','evidence_none','evidence_other','counterfactual_flip','continuation_nll')}
    secondary={}
    for native,peer,alpha in [
        ('B-native96-12101-2732','B-full128-12101-2732',.05/2),
        ('P10-native64-11101-ordinary-2732','P10-bass64-11101-ordinary-2732',.05/4),
        ('P10-native64-11101-ordinary-2732','P10-full64-11101-ordinary-2732',.05/4),
        ('ghost2-native96','B-bass96-10101-ordinary-2732',.05/4),
        ('ghost2-native96','B-full96-10101-ordinary-2732',.05/4)]:
        if native in arms and peer in arms:
            secondary[native+'__minus__'+peer]={m:pairs(arms[native],arms[peer],m,alpha)
                                               for m in ('rank_correct','open_em','open_f1','evidence_none','evidence_other','counterfactual_flip','continuation_nll')}
    descriptive={}
    for name,arm in arms.items():
        buckets=defaultdict(list)
        for row in arm['scores']['scores']['blind']:
            buckets[row['source']+':'+('single_token' if row['answer_tokens']==1 else 'multi_token')].append(row)
        strata={key:{'articles':len(rows),'rank_accuracy':float(np.mean([r['scores']['correct']['rank_correct'] for r in rows])),
                     'open_em':float(np.mean([r['scores']['correct']['open_em'] for r in rows]))} for key,rows in buckets.items()}
        retention={}
        if 'original' in arms:
            reference={r['id']:r for r in arms['original']['scores']['scores']['blind']}
            for domain in ('naturalquestions','triviaqa'):
                rows=[r for r in arm['scores']['scores']['blind'] if r['source']==domain]
                y=[int(reference[r['id']]['scores']['correct']['rank_correct']) for r in rows]
                x=[int(r['scores']['correct']['rank_correct']) for r in rows]
                retained=sum(i*j for i,j in zip(x,y));den=sum(y)
                retention[domain]={'reference_correct':den,'retained_correct':retained,'retention_fraction':retained/den if den else None,
                                   'new_error':sum((1-i)*j for i,j in zip(x,y)),'new_correct':sum(i*(1-j) for i,j in zip(x,y)),
                                   'scope':'Descriptive conditional retention, not a selected replacement primary cohort'}
        descriptive[name]={'answer_length_strata':strata,'versus_original_full':retention}
    output={'primary':primary,'secondary':secondary,'descriptive':descriptive,'arms':{k:{'layout':v['layout'],'checkpoint_sha256':v['checkpoint_sha256'],
                                        'summary':v['scores']['summary'],'fp32_reference_layout':v.get('fp32_reference_layout'),
                                        'quality_wall_s':v['scores']['wall_s']} for k,v in arms.items()},
            'scope':'Fixed article cohort; alpha=.05/12 for ranking primary family, separately labeled conservative endpoint-family intervals for open/control metrics. No pooling articles across training seeds, no open equivalence inferred from ranking.'}
    a.output.write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
