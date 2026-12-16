"""Secondary and diagnostic summaries. No token export."""
import json
import sys
from pathlib import Path
import numpy as np
from .phase17_analysis import analyze,ci,rank,rho


def predict(raw,trend):
    rows=raw['diag_Pfull']['rows']
    metrics={}
    for k in ['i4','i8','f16','bdr','dither','sr']:
        for begin in (0,32):
            sel=[r for r in rows if r['split']=='validation' and r['begin']==begin
                 and r['k']==k and r['layer'] in [0,23,47]]
            metrics[k+'_'+str(begin)]=np.array([r['metrics'] for r in sel]).mean((0,1)).tolist()
    tst=sorted([r for r in rows if r['split']=='test'],key=lambda r:(r['ix'],r['layer']))
    x=np.array([r['metrics'] for r in tst]).reshape(-1,3,4,9).mean(1).reshape(-1,9)
    a=trend['wiki_Pfull_i4_32']['kl']
    assert len(a)==len(x)==32
    def measures(i,b):
        u=rank(a[i])
        f=np.stack([rank(v[i]) for v in x[:,:3].T]).mean(0)
        return np.array([rho(u,b[i]),rho(u+.25*f,b[i])])
    out={}
    for n in [128,512]:
        b=trend['wiki_Pfull_i4_'+str(n)]['kl']
        u,v=measures(np.arange(len(b)),b)
        boot=np.array([measures(t,b) for t in np.random.default_rng(17001).integers(32,size=(10000,32))])
        out[n]=dict(direct=u,plus=v,gain=v-u,interval=np.quantile(boot[:,1]-boot[:,0],[.0125,.9875]).tolist())
    return dict(validation=metrics,prediction=out)


def assemble(root,d):
    raw,trend,pair,export=analyze(root,d)
    export('innovations',predict(raw,trend))
    a=raw['suite_Pfull']
    b=raw['rp_Pfull']
    export('upstream',dict(sq=a['rows'],triton=a['triton'],replay=b['checks']))
    details={}
    for key,z in raw.items():
        if key.startswith('tail_'):
            temp={}
            for r in z['rows']:
                if r['begin']>=4096:
                    temp.setdefault(r['k'],[]).append(r['nll'])
            y={k:np.mean(v,axis=0) for k,v in temp.items()}
            details[key]={k:dict(nll=ci(v),delta=ci(v-y['f32']),lower=int((v<y['f32']).sum())) for k,v in y.items()}
    export('tail',details)
    meta={}
    for name,x in raw.items():
        meta[name]={k:x[k] for k in ['digest','docs','articles','seed','packed','fixture','bank','choices','basis_bytes','unique'] if k in x}
    export('data',meta)
    old=root.parent/'elasticmamba-phase16'
    legacy={}
    for m in ['Pfull','Pnative','Pbass']:
        if 'legacy_'+m not in raw:
            continue
        ref=json.loads(next(old.glob('*/main_'+m+'.json')).read_bytes())
        assert ref['checkpoint']==raw['legacy_'+m]['checkpoint']
        for k in (['f32','f16'] if m=='Pfull' else ['f32']):
            for fld in ['color','number']:
                pick=lambda rs:np.concatenate([r['s'] for r in rs if r['field']==fld and r['i']<8])
                h=pick([r for r in ref['rows'] if r['kind']==k])
                y=pick(next(r['rows'] for r in raw['legacy_'+m]['rows'] if r['kind']==k))
                legacy[m+'_'+k+'_'+fld]=dict(rel=float(np.linalg.norm(h-y)/np.linalg.norm(h)),
                    max_abs=float(abs(h-y).max()),flips=int((h.argmax(-1)!=y.argmax(-1)).sum()))
    export('legacy',legacy)
    diffs={}
    for key,val in trend.items():
        if isinstance(val,dict):
            continue
        other=key.split('_')[0]+'_Pfull_f32'
        if other in trend:
            diffs[key]=ci(val-trend[other])
    export('vs_full',diffs)
    charts={}
    for key,arm in pair.items():
        if key.startswith(('mix_','window_','menu_','confirm_')):
            field=key.split('_')[-1]
            ref=pair['confirm_Pfull_f32_'+field][:len(arm)]
            charts[key]=dict(n=len(arm),gap=ci((arm-ref).mean(1)))
    export('conditional',charts)


if __name__=='__main__':
    assemble(Path(sys.argv[1]),Path('research/phase17/evidence'))
