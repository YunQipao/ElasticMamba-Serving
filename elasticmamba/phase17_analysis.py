"""Rebuild public aggregates from numerical receipts. Requires NumPy, no model access."""
import csv
import json
import sys
from pathlib import Path
import numpy as np


def ci(a,m=1):
    a=np.asarray(a,dtype=float)
    rng=np.random.default_rng(17001)
    means=a[rng.integers(len(a),size=(20000,len(a)))].mean(1)
    return [float(a.mean()),*np.quantile(means,[.025/m,1-.025/m]).tolist()]


def acc(scores):
    scores=np.asarray(scores)
    assert np.isfinite(scores).all()
    return (scores.argmax(-1)==[0,1,1,0]).astype(float)


def rank(a):
    a=np.asarray(a)
    return (a[:,None]>a).mean(1)+.5*(a[:,None]==a).mean(1)


def rho(x,y):
    x=rank(x)-.5
    y=rank(y)-.5
    return float(np.dot(x,y)/max(1.e-16,np.linalg.norm(x)*np.linalg.norm(y)))


def analyze(root,d):
    files=sorted(root.glob('*/[!_]*.json'))
    data={f.stem:json.loads(f.read_bytes()) for f in files if '_' in f.stem and not f.stem.startswith('private')}
    data={k:v for k,v in data.items() if isinstance(v,dict) and 'role' in v}
    d.mkdir(exist_ok=True,parents=True)
    def export(name,z):
        (d/(name+'.json')).write_text(json.dumps(z,indent=1,sort_keys=True,allow_nan=False)+'\n')
    panel,paired,tests,graph,external,lang,task,trend={},{},{},{},{},{},{},{}
    raw=[]
    for role,x in data.items():
        if 'gates' in x:
            graph[role]=dict(fp=[g['pass'] for g in x['gates']],unique=x['unique'],basis=x['basis_bytes'],
                             reserved=x.get('reserved'),checks=[])
            if not all(graph[role]['fp']):
                continue
        if 'articles' in x:
            for k in sorted({r['k'] for r in x['rows']}):
                rows=[r for r in x['rows'] if r['k']==k]
                key=role+'_'+k
                for j,s in enumerate(rows[0]['scores']):
                    cols={q:np.concatenate([r['scores'][j][q] for r in rows]) for q in ('kl','nll','top')}
                    name=key+'_'+str(s['end'])
                    lang[name]=dict(n=len(cols['kl']),begin=s['start'],end=s['end'],
                        ppl=float(np.exp(cols['nll'].mean())),**{q:ci(v) for q,v in cols.items()})
                    trend[name]=cols
                nll=sum(trend[key+'_'+str(s['end'])]['nll']*(s['end']-s['start']) for s in rows[0]['scores'])/s['end']
                trend[key]=nll
                lang[key]=dict(n=len(nll),nll=ci(nll),ppl=float(np.exp(nll.mean())),cost=rows[0]['cost'])
        for r in x.get('rows',[]):
            if 'gate' in r:
                graph[role]['checks'].append([r.get('kind',r.get('k')),r['gate']])
            if 'gen' in r:
                gen=r['gen']
                external[role+'_'+r['k']]=dict(capped=sum(not z['eos'] for z in gen),
                    new=sum(z['length'] for z in gen),correct=sum(z['correct'] for z in gen),
                    lengths=[z['length'] for z in gen],mean_rep=np.mean([z['rep'] for z in gen]),
                    wall=r['wall'])
            if not any(k in r for k in ['qa','scores','rows']) or 'articles' in x:
                continue
            block=r.get('rows',r.get('qa',r.get('scores',[])))
            groups={}
            for z in block:
                desc=z['field']
                if 'scores' in r:
                    desc+=f"_{z['pre']+z['steps']}_{z['gap']}_{z['steps']}"
                groups.setdefault(desc,[]).extend(z['s'])
            for field,s in groups.items():
                key=role+'_'+r.get('kind',r.get('k'))+'_'+field
                a=acc(s)
                paired[key]=a
                panel[key]=dict(n=len(a),bytes=r['cost']['total'],parts=r['cost']['parts'],
                    score=ci(a.mean(1)),joint=ci(a.min(1)),errors=int((1-a).sum()),
                    ties=int((np.array(s)[:,:,0]==np.array(s)[:,:,1]).sum()))
                for i,v in enumerate(s):
                    raw.append([key,i,*np.array(v).flatten()])
    for key,x in list(trend.items()):
        if isinstance(x,dict):
            continue
        ref=key.rsplit('_',1)[0]+'_f32'
        if ref in trend:
            lang[key]['delta']=ci(x-trend[ref])
    for phase,letter in [('confirm','P'),('rep','N')]:
        for u,v in [('f16','f32'),('i8','f16'),('i4','i8'),('e4','f16'),('sq48','i8')]:
            for base in ['native','bass','full']:
                for field in ['color','number']:
                    x=f'{phase}_{letter}full_{u}_{field}'
                    y=f'{phase}_{letter}{base}_'+('f32' if base=='full' else v)+'_'+field
                    if x in paired and y in paired:
                        a,b=paired[x],paired[y]
                        primary=phase=='confirm' and u in ['f16','i8','i4'] and base=='native'
                        tests[x+'-vs-'+y]=dict(delta=ci((a-b).mean(1),6 if primary else 1),
                            primary=primary,gained=int((a>b).sum()),lost=int((b>a).sum()))
    for name,obj in [('panel',panel),('paired',tests),('gates',graph),('generation',external),('language',lang)]:
        export(name,obj)
    with (root/'family-scores.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['arm','family']+[str(i) for i in range(8)])
        w.writerows(raw)
    with (d/'frontier.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['arm','bytes','n','accuracy','low','high','joint','errors'])
        for k,z in panel.items():
            w.writerow([k,z['bytes'],z['n'],*z['score'],z['joint'][0],z['errors']])
    return data,trend,paired,export


if __name__=='__main__':
    analyze(Path(sys.argv[1]),Path('research/phase17/evidence'))
