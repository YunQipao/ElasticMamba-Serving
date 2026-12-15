"""Family-level analysis of deidentified Phase 14 numbers. NumPy alone is sufficient."""
import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

FIELDS = ('color','number','relation')
BINS = [0,1,2,4]


def ci(x, primary=False, seed=None, comparisons=3):
    x=np.asarray(x,dtype=float)
    if not len(x):
        return None
    rng=np.random.default_rng(seed if seed is not None else (142102 if primary else 142103))
    alpha=.025/(comparisons if primary else 1)
    # The multinomial implementation is exact for the empirical distribution of a mean.
    vals,cnt=np.unique(x,return_counts=True)
    n=100000 if primary else 20000
    if len(vals)<10:
        means=(rng.multinomial(len(x),cnt/len(x),size=n)*vals).sum(1)/len(x)
    else:
        means=np.concatenate([x[rng.integers(0,len(x),(1000,len(x)))].mean(1)
                              for _ in range(n//1000)])
    return [float(x.mean()),*np.quantile(means,[alpha,1-alpha]).tolist()]


def cases(x,task):
    rr=sorted((r for r in x['rows'] if r['task']==task),key=lambda r:r['i'])
    assert [r['i'] for r in rr]==list(range(len(rr)))
    return np.asarray([r['scores'] for r in rr],float).reshape(-1,3,2,2)


def margins(a):
    return (a[...,0]-a[...,1])*[1.,-1.]


def calibration(x):
    m=np.concatenate([margins(cases(x,t))[:,1:].ravel() for t in FIELDS])
    temperatures=np.geomspace(.25,4,401)
    nll=np.logaddexp(0,-m[:,None]/temperatures).mean(0)
    idx=nll.argmin()
    return dict(T=temperatures[idx],logloss_raw=np.logaddexp(0,-m).mean(),
                logloss_cal=nll[idx],edge=bool(idx in (0,400)))


def measures(a,T):
    m=margins(a)
    e,l=m[:,1,0],m[:,2,0]
    target=a[:,1,0,0]-a[:,2,0,0]
    rival=a[:,2,0,1]-a[:,1,0,1]
    effect=(l<=0).astype(int)-(e<=0).astype(int)
    assert np.allclose(target+rival,e-l,atol=1e-10)
    return dict(early=e,late=l,raw_loss=e-l,target_loss=target,rival_gain=rival,
                loss_scaled=(e-l)/T,target_scaled=target/T,rival_scaled=rival/T,
                effect=effect,scaled=e/T)


def cohort(a,T):
    v=measures(a,T)
    m=margins(a)
    out=dict(n=len(a),wrong=(m[:,:,0]<=0).sum(0).tolist(),
             switch=(m>0).all(2).sum(0).tolist(),early_acc=ci(m[:,1,0]>0),
             late_acc=ci(m[:,2,0]>0),new=int(sum(v['effect']>0)),rescued=int(sum(v['effect']<0)),
             correct_score=a[:,:,0,0].mean(0).tolist(),alternate_score=a[:,:,0,1].mean(0).tolist(),
             late_logloss_cal=np.logaddexp(0,-v['late']/T).mean(),
             late_logloss_raw=np.logaddexp(0,-v['late']).mean())
    out.update({k:ci(j) for k,j in v.items()})
    out['capable']=bool(all(out[z][0]>=.65 and out[z][1]>.5 for z in ['early_acc','late_acc']))
    return out


def evaluate_pair(a,b,da,db,ta,tb,primary):
    n=min(len(a),len(b))
    x,y=measures(a[:n],ta),measures(b[:n],tb)
    u,v=measures(da,ta),measures(db,tb)
    def subset(mask,main=False):
        r=dict(n=int(sum(mask)),excluded=int(n-sum(mask)))
        for key in ['effect','target_loss','rival_gain','raw_loss','loss_scaled',
                    'target_scaled','rival_scaled','early','scaled']:
            r[key]=ci((x[key]-y[key])[mask],primary=primary and main and key=='effect')
        return r
    result=dict(all=subset(np.ones(n,bool),True))
    for key,ws in [('scaled',[.375,.75,1.5]),('early',[.75])]:
        low=max(np.quantile(z[key],.025) for z in (u,v))
        high=min(np.quantile(z[key],.975) for z in (u,v))
        for w in ws:
            ok=(np.minimum(x[key],y[key])>=low)&(np.maximum(x[key],y[key])<=high)
            ok &= abs(x[key]-y[key])<=w
            result[key+str(w)]=dict(support=[low,high],**subset(ok))
    result['same_bin']=subset(np.digitize(x['early'],BINS)==np.digitize(y['early'],BINS))
    groups=np.digitize(v['scaled'],BINS)
    label=v['late']<=0
    table=np.array([(label[groups==i].sum()+.5)/((groups==i).sum()+1)
                    if (groups==i).any() else label.mean() for i in range(5)])
    px,py=[table[np.digitize(g['scaled'],BINS)] for g in (x,y)]
    late_x,late_y=[(g['late']<=0).astype(float) for g in (x,y)]
    result['transport']=dict(lookup=table.tolist(),predicted_late_gap=ci(px-py),
                             actual_late_gap=ci(late_x-late_y),residual=ci(late_x-late_y-px+py),
                             Brier_student=np.mean((late_x-px)**2),Brier_full=np.mean((late_y-py)**2),
                             Brier_constant=np.mean((late_x-label.mean())**2))
    return result


def primary_analysis(raw):
    dev={k[4:]:x for k,x in raw.items() if k.startswith('dev_')}
    cal={k:calibration(x) for k,x in dev.items()}
    main={k[5:]:x for k,x in raw.items() if k.startswith('main_')}
    result={}
    for k,x in main.items():
        assert (x['checkpoint'],x['order'])==(dev[k]['checkpoint'],dev[k]['order'])
        result[k]={t:cohort(cases(x,t),cal[k]['T']) for t in FIELDS}
    paired={}
    for k in main:
        if k[0] in 'PBSW':
            ref=k[0]+'full'
        elif k=='ghost':
            ref='orig'
        else:
            continue
        if k==ref or ref not in main:
            continue
        paired[k]={t:evaluate_pair(cases(main[k],t),cases(main[ref],t),cases(dev[k],t),
                        cases(dev[ref],t),cal[k]['T'],cal[ref]['T'],k=='Pnative') for t in FIELDS}
    contrasts={}
    for k in ['native64_ordinary','native64_matrix','protected','native64_language']:
        if k not in main or 'native64_carry' not in main:
            continue
        for t in FIELDS:
            a,b=[margins(cases(main[z],t))[:,2,:] for z in ('native64_carry',k)]
            contrasts[k+'.'+t]=dict(late=ci((a[:,0]>0)*1.-(b[:,0]>0),True,142104,12),
                                      switch=ci((a>0).all(1)*1.-(b>0).all(1),True,142104,12))
    return dict(calibration=cal,scores=result,differences=paired,carry=contrasts)


def articles(x):
    scores=np.asarray([r['scores'] for r in x['rows']])
    em=np.asarray([r['em'] for r in x['rows']])
    m=(scores[:,:,0]-scores[:,:,1])*[1.,-1.,1.,1.]
    return dict(n=len(m),ranks=[ci(a>0) for a in m.T],greedy_token=(em>0).sum(0).tolist(),
                numeric_exact=(em==1).sum(0).tolist(),switch=ci((m[:,:2]>0).all(1)),
                margin=m.mean(0).tolist(),manifest=x['manifest'])


def panels(x):
    tab={}
    for t in FIELDS+('random','entity'):
        scores=[r['scores'] for r in x['rows'] if r['task']==t]
        tabs={}
        for name in sorted(set().union(*(s.keys() for s in scores))):
            z=np.array([s[name] for s in scores if name in s])
            v=(z[:,0]-z[:,1])*(-1 if name=='lateTwin' else 1)
            tabs[name]=dict(n=len(z),correct=int(sum(v>0)),mean=v.mean())
        tab[t]=tabs
    return tab


def collect(root):
    items={}
    cost={}
    intervals=[]
    queues={}
    for d in sorted(root.iterdir()):
        if not (d/'_summary.json').exists():
            continue
        queues[d.name]=json.loads((d/'_summary.json').read_text())
        for p in sorted(d.glob('*.json')):
            if p.name.startswith('_'):
                continue
            z=json.loads(p.read_text())
            meta=json.loads((d/('_'+p.name)).read_text())
            assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']
            assert z['role']==p.stem and p.stem not in items
            items[p.stem]=z
            s,e=[datetime.fromisoformat(meta[k].replace('Z','+00:00')).timestamp() for k in ('start','end')]
            intervals.append((s,e))
            cost[p.stem]=dict(queue=d.name,seconds=e-s,sha256=meta['sha256'],
                 **{k:v for k,v in z.items() if k not in ('rows','cases','outputs')})
    failures={}
    if (root/'_failure.json').exists():
        for k,z in json.loads((root/'_failure.json').read_text()).items():
            if 'start' in z:
                s,e=[datetime.fromisoformat(z.pop(t).replace('Z','+00:00')).timestamp() for t in ('start','end')]
                intervals.append((s,e))
                z['seconds']=e-s
            failures[k]=z
    edges=sorted({t for pair in intervals for t in pair})
    busy=sum(b-a for a,b in zip(edges,edges[1:]) if any(s<=a and e>=b for s,e in intervals))
    concurrency=max(sum(s<=a<e for s,e in intervals) for a in edges)
    return items,dict(arms=cost,queues=queues,failures=failures,max_simultaneous=concurrency,process_s=sum(b-a for a,b in intervals),
                      busy_s=busy,span_s=edges[-1]-edges[0])


def paired_extra(raw):
    out={}
    for k,x in raw.items():
        if k.startswith('natural_') and k[8:] not in ('Pfull','Bfull','Sfull','orig'):
            ref=raw['natural_'+k[8]+'full']
            assert x['manifest']==ref['manifest']
            def vals(doc):
                rows=doc['rows']
                s=np.asarray([r['scores'] for r in rows])
                m=(s[:,:,0]-s[:,:,1])*[1.,-1.,1.,1.]
                e=(np.asarray([r['em'] for r in rows])==1)
                return dict(orig=m[:,0]>0,swap=m[:,1]>0,both=(m[:,:2]>0).all(1),
                            orig_open=e[:,0],swap_open=e[:,1],both_open=e[:,:2].all(1),
                            useful=(m[:,0]>0)*1.-(m[:,2]>0))
            a,b=vals(x),vals(ref)
            g=np.asarray([r['later'] for r in x['rows']],bool)
            diff=a['both']*1.-b['both']
            out[k]={t:ci(a[t]*1.-b[t]) for t in a}
            out[k].update(target_earlier=ci(diff[~g]),target_later=ci(diff[g]))
        if k.startswith('panel_'):
            out[k]={}
            for task in FIELDS:
                rs=[r['scores'] for r in x['rows'] if r['task']==task]
                def harm(s,j):
                    return float(s[j][0]<=s[j][1])
                out[k][task]={}
                for a,b in [('late','early'),('beforeRival','afterRival'),('similar','sham'),
                            ('update','late'),('Lboth','Lpost'),('Lboth','Lother'),
                            ('Lpre','Epre'),('Lpost','Epost'),('Lboth','Eboth'),('Lnone','Enone')]:
                    z=[s for s in rs if a in s and b in s]
                    out[k][task][a+'-'+b]=dict(n=len(z),different_scores=sum(s[a]!=s[b] for s in z),
                        error=ci([harm(s,a)-harm(s,b) for s in z]))
        if k.startswith('main_'):
            out[k]={}
            for t in FIELDS:
                a=cases(x,t)
                m=margins(a)
                result={}
                for j,name in enumerate(['neutral','early','late']):
                    result[name]=dict(twin_correct=int(sum(m[:,j,1]>0)),twin_means=a[:,j,1,:].mean(0).tolist(),
                        joint=ci((m[:,j]>0).all(1)),score_response=ci(m[:,j].sum(1)))
                # Diagnostic split of score crossings, no causal or probability interpretation.
                v=measures(a,1)
                flip=v['effect']>0
                left=v['early']<=v['target_loss']
                right=v['early']<=v['rival_gain']
                result['crossing']={name:int(sum(flip&test)) for name,test in [
                    ('target_only',left&~right),('rival_only',right&~left),
                    ('both_sufficient',left&right),('neither_alone',~left&~right)]}
                assert sum(result['crossing'].values())==sum(flip)
                result['n_tokens']=sorted(set(r['n'] for r in x['rows'] if r['task']==t))
                out[k][t]=result
    return out



def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    raw,account=collect(a.root)
    def emit(name,z):
        (a.dest/(name+'.json')).write_text(json.dumps(z,indent=1,sort_keys=True,allow_nan=False)+'\n')
    import sys
    from .phase14_diagnostics import diagnostics, within_suffix, crossed_panel, stride_panel, heldout
    emit('heldout',heldout(raw,ci))
    emit('stride',stride_panel(raw,ci))
    emit('keys',crossed_panel(raw,ci))
    emit('recovery',diagnostics(raw,ci))
    emit('suffix',within_suffix(raw,sys.modules[__name__]))
    emit('cost',account)
    emit('paired',paired_extra(raw))
    emit('margins',primary_analysis(raw))
    emit('natural',{k:articles(x) for k,x in raw.items() if k.startswith('natural_')})
    emit('controls',{k:panels(x) for k,x in raw.items() if k.startswith('panel_')})


if __name__=='__main__':
    main()
