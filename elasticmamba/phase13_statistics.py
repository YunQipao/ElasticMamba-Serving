"""Paired supplementary article/fact-family analysis; never selects confirmation outcomes."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np


def interval(values,alpha,rng,draws=100000):
    v=np.asarray(values,dtype=np.float64)
    if not len(v):return {'n':0,'mean':None,'lo':None,'hi':None,'alpha':alpha}
    unique,counts=np.unique(v,return_counts=True)
    if len(unique)<=5:
        samples=rng.multinomial(len(v),counts/len(v),size=draws)@unique/len(v)
    else:
        samples=np.concatenate([v[rng.integers(len(v),size=(min(1000,draws-begin),len(v)))].mean(1) for begin in range(0,draws,1000)])
    lo,hi=np.quantile(samples,[alpha/2,1-alpha/2]);return {'n':len(v),'mean':float(v.mean()),'lo':float(lo),'hi':float(hi),'alpha':alpha,'resamples':draws}


def qa_values(row,source,metric):
    split=row['split'];return {r['cluster']:r['scores']['correct'][metric] if metric!='continuation_nll' else r['continuation_nll'] for r in row['qa']['scores'][split] if r['source']==source and (metric=='continuation_nll' or metric in r['scores']['correct'])}


def memory_values(row,task):
    domain,condition=task.split(':');return {r['id']:float(r['correct']) for r in row['memory'] if r['domain']==domain and r['condition']==condition}


def paired(a,b,alpha,rng):
    if a.keys()!=b.keys():raise ValueError('paired article/fact families differ')
    ids=sorted(a);result=interval([float(a[k])-float(b[k]) for k in ids],alpha,rng)
    if all(a[k] in (0,1) and b[k] in (0,1) for k in ids):
        result['paired_outcomes']={'retained_correct':sum(bool(a[k]) and bool(b[k]) for k in ids),'new_error':sum(not a[k] and bool(b[k]) for k in ids),'new_correct':sum(bool(a[k]) and not b[k] for k in ids)}
    result['noninferior_5pp']=bool(result['lo']>=-.05-1e-12) if result['n'] else None
    return result


def summarize(rows):
    arms={}
    for name,r in sorted(rows.items()):
        arm={'layout':r['layout'],'checkpoint_sha256':r['checkpoint_sha256'],'fixture_sha256':r['fixture_sha256'],'order_sha256':r['order_sha256'],'memory_families':r['memory_families'],'memory_seed':r['memory_seed'],'merge_gate_pass':r['merge_gate']['passed'] if r['merge_gate'] else None,'qa':{},'memory':{},'source_numeric_sha256':r['_source_sha256'],'wall_s':r['wall_s'],'peak_allocated_bytes':r['peak_allocated_bytes']}
        for source in ('naturalquestions','triviaqa'):
            arm['qa'][source]={m:{'n':len(v),'mean':float(np.mean(list(v.values()))) if v else None} for m in ('rank_correct','open_em','open_f1','continuation_nll') if (v:=qa_values(r,source,m))}
        for source in ('naturalquestions','triviaqa'):
            qsum=r['qa']['summary'][r['split']][source];arm['qa'][source]['context_controls']={k:qsum[k]['rank_correct']['mean'] for k in ('none','unrelated','counterfactual','reference_history') if k in qsum}
            arm['qa'][source]['context_controls']['correct_minus_none_point']=qsum['correct']['rank_correct']['mean']-qsum['none']['rank_correct']['mean'] if 'none' in qsum else None
        for domain in ('color','number','relation'):
            for condition in ('near','far'):
                v=memory_values(r,domain+':'+condition);arm['memory'][domain+':'+condition]={'n':len(v),'mean':float(np.mean(list(v.values())))}
        arms[name]=arm
    return arms


def contrast(a,b,alpha,rng,secondary_alpha=None,nll_alpha=None):
    result={'qa':{},'memory':{},'secondary':{}}
    for source in ('naturalquestions','triviaqa'):
        result['qa'][source]=paired(qa_values(a,source,'rank_correct'),qa_values(b,source,'rank_correct'),alpha,rng)
        result['secondary'][source]={}
        for metric in ('open_em','open_f1','continuation_nll'):
            v=paired(qa_values(a,source,metric),qa_values(b,source,metric),(nll_alpha or secondary_alpha or alpha) if metric=='continuation_nll' else (secondary_alpha or alpha),rng);v.pop('noninferior_5pp',None)
            result['secondary'][source][metric]=v
    for domain in ('color','number','relation'):
        for condition in ('near','far'):
            task=domain+':'+condition;result['memory'][task]=paired(memory_values(a,task),memory_values(b,task),alpha,rng)
    result['scope']='Binary main endpoints paired by independent article or fact family. Near/far are not pooled as extra units. Open/F1/continuation secondary; empirical zero widths do not establish population equality.'
    return result


def load_rows(folder):
    rows={}
    for p in sorted(folder.glob('evaluations/*.json')):
        r=json.loads(p.read_text());
        if p.name=='standalone.json':continue
        assert r['split']=='blind';r['_source_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();rows[r['name']]=r
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rng=np.random.default_rng(130713);rows=load_rows(a.records/'confirmation');result={'interpolation':{'arms':summarize(rows),'contrasts':{}},'efficient_replay':{},'scope':'Phase13 supplementary confirmation, never repairs or selects Phase12 primary endpoints. Frozen .75 selection and680 training endpoints only. No new full-model-equivalence claim.'}
    if 'a075' in rows:
        for peer in ('a000','a100'):
            if peer in rows:result['interpolation']['contrasts']['a075__minus__'+peer]=contrast(rows['a075'],rows[peer],.05/16,rng)
    replay=load_rows(a.records/'replay-quality') if (a.records/'replay-quality').exists() else {};result['efficient_replay']['arms']=summarize(replay);result['efficient_replay']['contrasts']={};result['efficient_replay']['large_pool_reference']={}
    for layout in ('native96','bass96','full96'):
        left='DEFICIT-'+layout;right='RANDOM-'+layout
        if left in replay and right in replay:result['efficient_replay']['contrasts'][left+'__minus__'+right]=contrast(replay[left],replay[right],.05/24,rng,.05/12,.05/6)
    if 'a100' in rows:
        for name in ('RANDOM-native96','DEFICIT-native96'):
            if name in replay:result['efficient_replay']['large_pool_reference'][name+'__minus__P12BAL']=contrast(replay[name],rows['a100'],.05/16,rng)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'interpolation_arms':len(rows),'interpolation_contrasts':len(result['interpolation']['contrasts']),'replay_arms':len(replay)}))

if __name__=='__main__':main()
