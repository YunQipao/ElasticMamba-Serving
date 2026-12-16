"""Per-family continuous effects, rescue and delayed persistence. No resampling of queries."""
import sys,json
from pathlib import Path
import numpy as np
from .phase15_stats import ci,write
SIGNS=np.array([1,-1,-1,1])

def get(root,name,arm):
    files=list(root.glob('*/'+name+'_P'+arm+'.json'))
    assert len(files)==1
    return json.loads(files[0].read_text())

def correlation(x,y):
    x=x-x.mean()
    y=y-y.mean()
    return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))

def response(rows):
    m=np.array([x['scores'] for x in rows])
    y=((m[:,:,0]-m[:,:,1])*SIGNS).mean(1)
    def by(key):
        a=np.array([x[key] for x in rows]).mean(1)
        return dict(means=a.mean(0).tolist(),r=[correlation(v,y) for v in a.T])
    a=np.array([x['by_layer'] for x in rows]).mean((1,2))
    return dict(n=len(y),r=correlation(a,y),by_layer=by('by_layer'),by_head=by('by_head'))

def shifts(m,full,j,t):
    x=m[:,0,:,t]
    y=m[:,j,:,t]
    ok=x>0
    good=y>0
    wrong=(~ok)&(full[:,0,:,t]<=0)
    change=y-x
    return dict(correct=int(ok.sum()),fixed=int((good&~ok).sum()),lost=int((ok&~good).sum()),
        initial4=int(ok.all(1).sum()),after4=int(good.all(1).sum()),
        common=int(wrong.sum()),common_fixed=int((wrong&good).sum()),
        common_full=int((wrong&(full[:,j,:,t]>0)).sum()),
        ability=ci(ok.mean(1)),post=ci(good.mean(1)),delta=ci(change.mean(1)),
        net=ci(good.mean(1)-ok.mean(1)),per_query=change.mean(0).tolist(),
        extra=ci((change-(full[:,j,:,t]-full[:,0,:,t])).mean(1)))

def summarize(root):
    arms=['full','native','bass']
    result={}
    for task in ['color','relation']:
        metrics={}
        for arm in arms:
            z=get(root,'edit',arm)
            assert len(z['rows'])==48 and all(r['passed'] for r in z['rows'])
            key=z['labels']
            rows=[r for r in z['rows'] if r['task']==task]
            assert [r['i'] for r in rows]==list(range(24))
            sc=np.array([r['scores'] for r in rows])
            margins=(sc[...,0]-sc[...,1])*SIGNS[:,None]
            if arm=='full':full=margins
            vals={}
            for i,label in enumerate(key[1:],1):
                vals[label]=[shifts(margins,full,i,t) for t in range(2)]
            def delta(y):
                return (y[:,key.index('I7.48')]-y[:,0])
            def controls(y):
                return {k:ci((delta(y)-(y[:,key.index(k)]-y[:,0]))[:,:,0].mean(1))
                        for k in ('I1.48','I2.48','I6.48','I9.48')}
            response_rows=[r for r in get(root,'path',arm)['rows'] if r['task']==task]
            metrics[arm]=dict(controls=controls(margins),read=response(response_rows),scale=z['scale'],
                max_error=max(r['error'] for r in rows),checks=sum(r['checks'] for r in rows),
                rel=max(r['rel'] for r in rows),absolute=max(r['max_abs'] for r in rows),edits=vals)
        result[task]=metrics
    return result

def texts(root):
    out={}
    for name in ['drop','finance']:
        ds={}
        for arm in ['full','native','bass']:
            rows=[r for r in get(root,'nat',arm)['rows'] if r['task']==name]
            assert [r['i'] for r in rows]==list(range(len(rows)))
            a=np.array([r['scores'] for r in rows])
            z=(a[:,:,0]-a[:,:,1])*[1,-1,-1,1,1,-1,1,-1]
            hit=z>0
            g=np.array([r['greedy'] for r in rows])==[0,1,1,0,0,1,0,1]
            v=dict(single=hit[:,:4].mean(1),joint=hit[:,:4].all(1).astype(float),
                   bc=z[:,:4].mean(1),open=g[:,:4].mean(1),
                   vs_irrelevant=hit[:,:2].mean(1)-hit[:,6:].mean(1))
            if arm=='full':base=v
            ds[arm]={k:dict(value=ci(a),vs_full=ci(a-base[k])) for k,a in v.items()}
        out[name]=ds
    return out

def boundary(root):
    out={}
    for arm in ['full','native','bass']:
        rr=get(root,'boundary',arm)['rows']
        out[arm]=dict(failed=sum(r['failed'] for r in rr),comparisons=sum(r['comparisons'] for r in rr),
            max_abs=max(r['max_abs'] for r in rr),rel=max(r['rel'] for r in rr),
            isolated=all(r['branch_isolated'] for r in rr),raw=rr[0]['raw'],stored=rr[0]['stored'])
    if not any(v['failed'] for v in out.values()):
        for arm in out:
            for t in ['color','number']:
                s=np.concatenate([np.asarray(r['scores']) for r in get(root,'boundary',arm)['rows'] if r['task']==t])
                out[arm][t]=[ci((((x[:,:,0]-x[:,:,1])*SIGNS)>0).mean(1)) for x in s.transpose(1,0,2,3)]
    return out

if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:3])
    for k,v in [('nat',texts),('boundary',boundary),('edit',summarize)]:
        if list(root.glob('*/'+k+'_Pbass.json')):write(dest/(k+'_effects.json'),v(root))
