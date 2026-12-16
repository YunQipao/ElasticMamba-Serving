"""Run with python -m elasticmamba.phase15_stats ARCHIVE OUTPUT."""
from pathlib import Path
import sys, json
import numpy as np
from .phase14_stats import ci as boot

def ci(x,main=False):
    return boot(x,main,152102 if main else 152103,4)

def data(root,mode,role):
    files=list(root.glob('*/'+mode+'_'+role+'.json'))
    assert len(files)==1,(role,files)
    return json.loads(files[0].read_text())['rows']

def block(rr,field,kind='base',setting=None):
    return [r for r in rr if r['task']==field and r['kind']==kind and
            (not setting or (r['load'],r['gap'],r['var'])==tuple(setting))]

def decode(rr):
    a=np.array([np.array(v['scores'][:4]) for v in rr])
    b=np.array([v['scores'][4:8] for v in rr])
    m=(a[:,:,0]-a[:,:,1])*[1,-1,-1,1]
    c=(b[:,:,0]>b[:,:,1]).astype(float)
    hit=m>0
    bind=hit.mean(1)
    content=c[:,:2].mean(1)
    key=c[:,2:].mean(1)
    return dict(m=m,a=a,hit=hit,binding=bind,all4=hit.all(1),bc=m.mean(1),
                content=content,key=key,select=(key+content)*.5-bind)

def temp(m):
    t=np.geomspace(.25,4,401)
    return float(t[np.logaddexp(0,-m.ravel()[:,None]/t).mean(0).argmin()])

def support(u,v,a,b,w):
    lo=max(np.quantile(z,.025) for z in (u,v))
    hi=min(np.quantile(z,.975) for z in (u,v))
    return ((np.minimum(a,b)>=lo)&(np.maximum(a,b)<=hi)&(abs(a-b)<=w)),[lo,hi]

def capable(arr):
    m,l,_=ci(arr)
    return m>=.65 and l>.50

def design(root,mode='dev'):
    x=[data(root,mode,r) for r in ('Pfull','Pnative')]
    choices=[]
    for setting in dict.fromkeys((r['load'],r['gap'],r['var']) for r in x[0]):
        cells=[[decode(block(z,t,setting=setting)) for z in x] for t in ('color','number')]
        ts=[temp(np.concatenate([cell[i]['m'] for cell in cells])) for i in range(2)]
        metric=('binding','content','key')
        rates=[[v[k].mean() for k in metric] for v,_ in cells]
        passed=np.array([[capable(v[k]) for k in metric] for v,_ in cells])
        counts=[]
        for cell in cells:
            a,b=[v['m'][:,0]/t for v,t in zip(cell,ts)]
            counts.append(int(support(a,b,a,b,.75)[0].sum()))
        score=(bool(passed.all()),int(passed[:,0].sum()),int(passed[:,1:].sum()),min(counts),-abs(np.mean(rates,0)[0]-.8))
        choices.append(dict(setting=setting,rates=rates,gates=passed.tolist(),support=counts,T=ts,score=score))
    return dict(chosen=max(choices,key=lambda x:x['score'])['setting'],designs=choices)
def ece(m,t):
    p=1/(1+np.exp(-abs(m.ravel())/t))
    right=(m.ravel()>0).astype(float)
    return float(sum(abs((right-p)[np.minimum((p*10).astype(int),9)==b].sum()) for b in range(10))/len(p))

def describe(rr,t=1.):
    d=decode(rr);a=d['a'];m=d['m']
    y=np.array([0,1,1,0])
    pred=a.argmax(-1)
    n=len(rr)
    out={k:ci(d[k]) for k in ('binding','content','key','all4','bc','select')}
    out.update(n=n,ability=[capable(d[k]) for k in ('binding','content','key')],
               matrix=[[int(np.sum(pred[:,y==i]==j)) for j in range(a.shape[2])] for i in range(2)],
               correct=a[:,range(4),y].mean(0).tolist(),wrong=a[:,range(4),1-y].mean(0).tolist(),
               margins=m.mean(0).tolist(),scaled=(m/t).mean(0).tolist(),
               total_margin=(m*np.array([2 if r.get('kind')=='inverse' else r['length'] for r in rr])[:,None]).mean(0).tolist(),
               ECE=[ece(m,1.),ece(m,t)],multi=ci((pred==y).mean(1)),
               ties=int((m==0).sum()),joint=float(((d['content']==1)&(d['key']==1)&~d['all4']).mean()))
    g=np.array([r['greedy'] for r in rr if r['greedy']])
    if len(g):out.update(open_n=len(g),exact=ci((g==y).mean(1)))
    return out

def compare(x,y,primary=False):
    v={k:ci(x[k].astype(float)-y[k],primary and k=='select') for k in ('select','binding','content','key','all4','bc')}
    v['per_control']=[ci((x[k]-x['binding'])-(y[k]-y['binding'])) for k in ('content','key')]
    return v

def matches(pair,field):
    terms=[];effects=[]
    for rr,t in pair:
        dev,base,same=[decode(block(rr,field,k))['m'] for k in ('cal','base','same')]
        terms.append((dev[:,0],base[:,0],t))
        effects.append((base>0).astype(float)-(same>0))
    dif=effects[0]-effects[1]
    out=dict(all=ci(dif[:,0]),mean4=ci(dif.mean(1)))
    for key,w in [('raw',.75),('strict',.75),('half',.375),('wide',1.5)]:
        (u,a),(v,b)=[(d/t,z/t) if key!='raw' else (d,z) for d,z,t in terms]
        ix,lim=support(u,v,a,b,w)
        out[key]=dict(n=int(ix.sum()),excluded=int((~ix).sum()),prop=float(ix.mean()),range=lim,
                      excess=ci(dif[ix,0]),four=ci(dif[ix].mean(1)))
    return out

def joint(root,mode,prefix):
    rr={k:data(root,mode,prefix+k) for k in ('full','native','bass')}
    tt={k:temp(decode([r for r in rows if r['kind']=='cal'])['m']) for k,rows in rr.items()}
    out=dict(T=tt)
    for f in ('color','number'):
        res={}
        for kind in ('base','same'):
            cell={k:block(r,f,kind) for k,r in rr.items()}
            for v in cell.values():assert [r['i'] for r in v]==list(range(256))
            val={k:describe(r,tt[k]) for k,r in cell.items()}
            for k in ('native','bass'):
                val[k+'_vs_full']=compare(decode(cell[k]),decode(cell['full']),prefix in ['L','N'] and k=='native' and kind=='base')
            res[kind]=val
        res['support']={k:matches([(rr[j],tt[j]) for j in (k,'full')],f) for k in ('native','bass')}
        out[f]=res
    return out

def natural(rows,field):
    rr=[r for r in rows if r['task']==field]
    m=np.asarray([r['scores'] for r in rr])
    aligned=(m[:,:,0]-m[:,:,1])*[1,-1,-1,1,1,-1,1,-1]
    ok=(aligned>0).astype(float)
    g=np.asarray([r['greedy'] for r in rr])==[0,1,1,0,0,1,0,1]
    out=dict(n=len(rr),lengths=sorted(set(r['length'] for r in rr)),all4=ci(ok[:,:4].min(1)),
             bc=ci(aligned[:,:4].mean(1)),gain=ci((ok[:,:2]-ok[:,4:6]).mean(1)))
    for j,k in enumerate(('orig','swap','absent','irrelevant')):
        out[k]=ci(ok[:,2*j:2*j+2].mean(1))
        out[k+'_exact']=ci(g[:,2*j:2*j+2].mean(1))
    return out

def write(path,z):
    path.write_text(json.dumps(z,allow_nan=False,indent=1)+'\n')

def run(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/'design.json',design(root))
    for pre in 'LNP':
        if list(root.glob('*/main_'+pre+'bass.json')):write(dest/(pre+'.json'),joint(root,'main',pre))
    for mode in ['panel','extra','nat','cross','prec']:
        out={}
        for f in sorted(root.glob('*/'+mode+'_*.json')):
            z=json.loads(f.read_text());rr=z['rows'];role=z['role'].split('_',1)[1]
            if mode=='nat':
                out[role]={k:natural(rr,k) for k in ['drop','finance']}
                out['sources']=z['banks']
            else:
                out[role]={k+'_'+v:describe(block(rr,k,v)) for k,v in sorted(set((r['task'],r['kind']) for r in rr))}
        if out:write(dest/(mode+'.json'),out)

if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
