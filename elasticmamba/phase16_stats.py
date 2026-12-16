"""Aggregate de-identified paired outputs without treating queries as iid."""
import json
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def write(p,a):
    p.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')


def ci(arr,alpha=.05):
    a=np.asarray(arr,float)
    if not len(a):return None
    r=np.random.default_rng(16001)
    boot=a[r.integers(0,len(a),(20000,len(a)))].mean(1)
    return [a.mean(),*np.quantile(boot,[alpha/2,1-alpha/2])]


def behavior(f):
    rows=read(f)['rows']
    out={}
    for field in ['color','number']:
        s=np.vstack([r['s'] for r in rows if r['field']==field]).reshape(-1,10,2)
        z=(s[:,:,0]-s[:,:,1])*[1,-1,-1,1,1,-1,1,-1,1,-1]
        out[field]=z
    return out


def temperatures(dev):
    x=np.geomspace(.25,4,401)
    return {k:x[np.logaddexp(0,-np.vstack(list(v.values()))[:,:4,None]/x).mean((0,1)).argmin()]
            for k,v in dev.items()}


def mask(df,dn,x,y):
    a,b=np.quantile([df,dn],[.025,.975],axis=1)
    return ((np.minimum(x,y)>=max(a))&(np.maximum(x,y)<=min(b))&(abs(x-y)<=.75))


def residual(z):
    return (z[:,4:8]>0).mean(1)-(z[:,:4]>0).mean(1)


def plan(p):
    f,n=behavior(p/'ac/fix_Pfull.json'),behavior(p/'ac/fix_Pnative.json')
    temp=temperatures(dict(F=f,N=n))
    def ctrl(x):return (np.vstack(list(x.values()))[:,4:]>0).mean()
    ctrl_dev={k:ctrl(behavior(p/f'ad/fixb{k}_Pfull.json')) for k in (3,4)}
    out={}
    for field in f:
        x=f[field][:,0]/temp['F']
        y=n[field][:,0]/temp['N']
        s=mask(x,y,x,y).mean()
        sd=(residual(n[field])-residual(f[field])).std(ddof=1)
        need=max((1.96*sd/.05)**2,50/max(s,1/128))
        out[field]=dict(support=s,sd=sd,n=int(8*np.ceil(need/8)))
    return dict(dev=out,control=ctrl_dev,target=ctrl(n),bits=min(ctrl_dev,key=lambda k:abs(ctrl_dev[k]-ctrl(n))),
                n=min(256,max(32,max(v['n'] for v in out.values()))))


def behavior_report(p,design):
    n,bits=design['n'],design['bits']
    dev,test={},{}
    for k in ['Pfull','Pnative','Pbass','degraded']:
        ctrl=k=='degraded'
        tag='ad' if ctrl else 'ac'
        suf=f'b{bits}_Pfull' if ctrl else '_'+k
        dev[k]=behavior(p/tag/f'fix{suf}.json')
        f=next(p.glob(f'*/a{n}{suf}.json'))
        test[k]=behavior(f)
    temp=temperatures(dev)
    report=dict(temp=temp)
    for field in ['color','number']:
        f=test['Pfull'][field]
        report[field]={}
        for k,r in test.items():
            x=r[field]
            b=x>0
            z=b[:,:4].astype(float)
            a=z.mean(1)
            j=z.min(1)
            y=x[:,:4]*[1,-1,-1,1]
            cal=x[:,:4]/temp[k]
            conf=1/(1+np.exp(-abs(cal)))
            ece=sum(abs(((conf-z)*(np.minimum(9,(10*conf).astype(int))==q)).mean()) for q in range(10))
            masks=[]
            for tau in (dict.fromkeys(test,1.),temp):
                fd=dev['Pfull'][field][:,0]/tau['Pfull']
                xd=dev[k][field][:,0]/tau[k]
                keep=mask(fd,xd,f[:,0]/tau['Pfull'],x[:,0]/tau[k])
                masks.append([int(keep.sum()),ci((residual(x)-residual(f))[keep])])
            suf=f'b{bits}_Pfull' if k=='degraded' else '_'+k
            g=np.vstack([r['g'] for r in read(next(p.glob(f'*/a{n}{suf}.json')))['rows']
                         if r['field']==field and r['g']]).reshape(-1,10)
            coupling=np.corrcoef(z[:,[0,2]].reshape(-1),z[:,[1,3]].reshape(-1))[0,1]
            baseline=a.mean()**4
            # Resample entire families and recompute both terms in each draw.
            rng=np.random.default_rng(16001)
            ix=rng.integers(0,len(z),(20000,len(z)))
            def departure(u):
                return u.min(1)[ix].mean(1)-u.mean(1)[ix].mean(1)**4
            draw=departure(z)
            pair=draw-departure((f[:,:4]>0).astype(float))
            cells={}
            for cell in range(4):
                sl=slice(cell,None,4)
                cells[str(cell)]=[float(a[sl].mean()),float(residual(x)[sl].mean())]
            report[field][k]=dict(single=ci(a),all4=ci(j),p4=baseline,excess=j.mean()-baseline,
                departure_ci=np.quantile(draw,[.025,.975]).tolist(),
                extra_departure_ci=np.quantile(pair,[.025,.975]).tolist(),
                independent_unequal=z.mean(0).prod(),pair_corr=coupling if np.isfinite(coupling) else None,
                content=ci(b[:,4:6].mean(1)),identity=ci(b[:,6:8].mean(1)),copy=ci(b[:,8:].mean(1)),
                contrast=ci(x[:,:4].mean(1)),calibrated=ci(cal.mean(1)),ece=ece,support=masks,
                residual=ci(residual(x)-residual(f),.025),
                vs_degraded=ci(residual(x)-residual(test['degraded'][field])),
                content_delta=ci(b[:,4:6].mean(1)-(f[:,4:6]>0).mean(1)),
                identity_delta=ci(b[:,6:8].mean(1)-(f[:,6:8]>0).mean(1)),
                binding_delta=ci(a-(f[:,:4]>0).mean(1)),
                free4=(g[:,:4]==[0,1,1,0]).mean(),constant_side=np.logical_or((y>0).all(1),(y<0).all(1)).mean(),
                confusion=[[int((y[:,jj]>0).sum()),int((y[:,jj]<0).sum())] for jj in [[0,3],[1,2]]],
                cells=cells,load=ci(a.reshape(-1,4)[:,[1,3]].mean(1)-a.reshape(-1,4)[:,[0,2]].mean(1)),
                length=ci(a.reshape(-1,4)[:,2:].mean(1)-a.reshape(-1,4)[:,:2].mean(1)))
    return report


def rho(a,b):
    def rank(x):
        x=np.array(x)
        return (x[:,None]>x).sum(1)+.5*(x[:,None]==x).sum(1)
    return np.corrcoef(rank(a),rank(b))[0,1]


def trace_report(p):
    data=read(p/'trace/trace_Pfull.json')
    rows=data['rows']
    out=dict(up=data['up'],max_state=max(z['residual'] for z in rows),
             max_read=max(z['read_residual'] for z in rows))
    for n in [32,64]:
        for k in ['once','f16','sr','b16','i8','proj','joint']:
            def v(field,which='discovery',kind=k):
                return np.concatenate([row[field] for row in rows if row['n']==n and row['split']==which and row['k']==kind])
            y=v('read','eval')
            r={j:rho(v(j,kind='once'),y) for j in ['state','sv','tail','ret']}
            r.update({j:rho(v(j),y) for j in ['pred','read','error']})
            ret=v('ret','eval')
            bins=np.array_split(np.argsort(ret),3)
            out[k+str(n)]=dict(avg=y.mean(),by_layer=y.reshape(3,-1).mean(1).tolist(),
                                propagation=v('boundary','eval').mean(),
                                thirds=[[ret[t].mean(),y[t].mean()] for t in bins],rho=r,
                                delta=r['pred']-max(r[j] for j in ('state','sv','tail')),
                                loop_s=sum(row.get('seconds',0) for row in rows if row['k']==k))
    return out


def lifecycle(p):
    table={}
    checks={}
    matrices={}
    for f in sorted(p.glob('*/*.json')):
        if f.stem.startswith('_') or f.stem.split('_')[0] not in {'pilot','main','axis','post','old','long'}:
            continue
        x=read(f)
        if 'role' not in x:continue
        for row in x['rows']:
            k='_'.join(map(str,[f.stem,row['kind'],row['field'],row['gap']]))
            if row['g'] is not None:checks[k]=row['g']
            matrices.setdefault(k,[]).extend(row['s'])
            table[k]=dict(n=0,cost=row['cost'],boundary=row['boundary'],b=row['b'],prefix=row['prefix'],
                          steps=row['steps'],style=row['style'],basis=x['basis_bytes'],weights=x['weights'],
                          peak=x['peak_bytes'],reserved=x['reserved'])
    out={}
    for k,mat in matrices.items():
        z=np.asarray(mat)
        sign=(z[:,:,0]-z[:,:,1])*[1,-1,-1,1]
        a=(sign>0)
        out[k]=a.mean(1)
        table[k].update(n=len(a),single=ci(out[k]),all4=a.all(1).mean(),contrast=ci(sign.mean(1)),
                        errors=int((~a).sum()),payload=sum(table[k]['cost']))
    diff={}
    for field in ('color','number'):
        key='main_Pfull_f16_'+field+'_32'
        if key not in out:continue
        a=out[key]
        for r in ['Pfull_f32','Pfull_once','Pfull_period','Pnative_f32','Pbass_f32']:
            other='main_'+r+'_'+field+'_32'
            if other not in out:continue
            b=out[other]
            x,y=[np.asarray(matrices[n]) for n in (key,other)]
            ok,bok=[(z[:,:,0]-z[:,:,1])*[1,-1,-1,1]>0 for z in (x,y)]
            diff[r+'_'+field]=dict(delta=ci(a-b,.025 if r=='Pnative_f32' else .05),
                  gained=int((ok&~bok).sum()),lost=int((~ok&bok).sum()),mean_abs=float(abs(x-y).mean()))
    return table,diff,checks


def text_report(p):
    res={}
    for f in p.glob('text/text_*.json'):
        for row in read(f)['rows']:
            trace=row['traces']
            free=np.asarray(row['free'])
            arms={}
            for name in ['drop','finance','relation','lambada']:
                v=np.array([z[1:] for z in row['scores'] if z[0]==name])
                if name=='lambada':
                    arms[name]=ci(v[:,3])
                else:
                    a=v[:,2].reshape(-1,4,2)
                    gold=v[:,4].reshape(-1,4,2)
                    arms[name]=ci(((a*(2*gold-1)).sum(2)>0).mean(1))
            res[f.stem+'_'+row['k']]=dict(nll=ci(np.mean(row['nll'],axis=1)),**arms,
                total=int(free[:,0].sum()),censored=int(sum(free[:,1]==0)),rep=free[:,2].mean(),
                drift=[[v['n'],v['logit'],*np.mean(np.reshape(v['drift'],(3,-1)),axis=1)] for v in trace])
    return res


def export(p,d):
    import csv
    e=d/'evidence'
    if (p/'ad/fixb4_Pfull.json').exists() and (p/'ac/fix_Pnative.json').exists():
        design=plan(p)
        write(e/'design.json',design)
        if all(list(p.glob('*/a'+str(design['n'])+s+'.json')) for s in
               ['_Pfull','_Pnative','_Pbass','b'+str(design['bits'])+'_Pfull']):
            write(e/'behavior.json',behavior_report(p,design))
    table,diff,checks=lifecycle(p)
    for k,v in [('lifecycle',table),('contrasts',diff),('gates',checks),('transfer',trace_report(p)),
                ('text',text_report(p)),('failed_scan',read(p/'audit/audit_Pfull.json')['rows'])]:
        if k=='failed_scan':
            for row in v:row.pop('s')
        write(e/(k+'.json'),v)
    with (e/'screen.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['condition','families','active','stored','mean','lo','hi','all4','basis','model'])
        for k,r in table.items():
            w.writerow([k,r['n'],r['payload'],sum(r['boundary']),*r['single'],r['all4'],r['basis'],r['weights']])


if __name__=='__main__':
    import sys
    export(Path(sys.argv[1]),Path('research/phase16'))
