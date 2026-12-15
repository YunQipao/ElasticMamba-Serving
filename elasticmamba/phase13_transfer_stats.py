"""Summarize the numeric transfer receipts. No texts, model data or identifiers exported."""
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np


def groups(rows, keys):
    g=defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def interval(v):
    # Pointwise paired cluster bootstrap. Fixed resampling for equal row counts.
    v=np.asarray(v,dtype=float)
    draw=np.random.default_rng(135810).integers(0,len(v),size=(20000,len(v)))
    return [float(v.mean()),*np.quantile(v[draw].mean(1),[.025,.975]).tolist()]


def metrics(rr):
    assert len({r['i'] for r in rr})==len(rr)
    d={key:np.array([r['logp'][key][0]-r['logp'][key][1] for r in rr])
       for key in rr[0]['logp']}
    a,b=d['A'],d['B']
    both=(a>0)&(b<0)
    acc=interval(.5*((a>0).astype(int)+(b<0)))
    out=dict(n=len(a),A=int(sum(a>0)),B=int(sum(b<0)),switch=int(sum(both)),
             acc=acc,above=bool(acc[0]>=.65 and acc[1]>.5),contrast=interval(a-b),
             answer_size=rr[0]['answer_size'],abs_margins={k:float(np.abs(x).mean()) for k,x in d.items()})
    if 'U' in d:
        out.update(abs_target=float(abs(a-b).mean()),abs_other=float(abs(a-d['U']).mean()),
                   abs_replacement=float(abs(a-d['R']).mean()),
                   sign_control=interval((a-b)*[r['random_sign'] for r in rr]))
    return out


def switches(rr):
    def success(r):
        (a,b),(c,d)=r['logp']['A'],r['logp']['B']
        return int(a>b and c<d)
    return np.array([success(r) for r in sorted(rr,key=lambda r:r['i'])])


def paired(a,b):
    assert sorted(r['i'] for r in a)==sorted(r['i'] for r in b)
    d=switches(a)-switches(b)
    return dict(gain=int(sum(d>0)),loss=int(sum(d<0)),difference=interval(d))


def patches(rows):
    data={}
    for (task,gap),rr in groups(rows,['task','gap']).items():
        ok=[r for r in rr if r['valid']]
        entry=dict(n=len(rr),valid=len(ok))
        if ok:
            for boundary in ['pre','write']:
                entry[boundary]={k:interval([r[boundary]['A']-r[boundary][k] for r in ok])
                                 for k in ok[0][boundary] if k!='A'}
            entry['norms']=np.mean([r['norms'] for r in ok],0).tolist()
        data[f'{task}.{gap}']=entry
    return data


def path(rr):
    p=np.array([r['logp'] for r in rr])
    margin=p[:,:,:,0]-p[:,:,:,1]
    diff=margin[:,:,0]-margin[:,:,1]
    trace=np.array([r['trace'] for r in rr])
    return trace[:,:,3].mean(1),diff[:,0]-diff[:,1],dict(
        n=len(rr),trace=trace.mean(0).tolist(),contrast=interval(diff[:,0]),
        last=interval(diff[:,0]-diff[:,1]),query=interval(diff[:,0]-diff[:,2]),
        noise=interval(diff[:,0]-diff[:,3]),excess=interval(diff[:,2]-diff[:,1]),
        switch=(((margin[:,:,0]>0)&(margin[:,:,1]<0)).sum(0)).tolist())


def pathstudy(allrows):
    result={}
    table={}
    for role,rows in allrows.items():
        good=[r for r in rows if r['valid']]
        cells={'.'.join(map(str,k)):path(rr)[2] for k,rr in
               groups(good,['task','gap','on','wrap']).items()}
        result[role]=dict(valid=len(good),total=len(rows),cells=cells)
        for (task,),rr in groups(good,['task']).items():
            x,y,_=path(rr)
            table[role,task]=(x,y,rr)
    fit=('full64Path','color')
    if fit in table:
        x,y,_=table[fit]
        slope,intercept=np.polyfit(x,y,1)
        for (role,task),(u,v,rows) in table.items():
            if 'Dense' in role:
                continue
            target=slope*u+intercept
            delta=(target-v)**2-(y.mean()-v)**2
            families=defaultdict(list)
            for r,z in zip(rows,delta):
                families[r['i']].append(z)
            result[role][task]=dict(slope=slope,intercept=intercept,n_families=len(families),
                r=np.corrcoef(u,v)[0,1],rmse=np.mean((target-v)**2)**.5,
                baseline=np.mean((y.mean()-v)**2)**.5,
                mse_delta=interval([np.mean(z) for z in families.values()]))
    return result


def estimate(x):
    # Major multiply-adds. Both full input GEMM and frozen output projection propagate gradients.
    p=x['teacher_positions']
    # 32 color + 32 number, 5 sequences/update. Head lookup includes padded logits.
    head=2*1024*50288*5*32*(34+36)
    def flop(kind,student):
        n=64 if kind=='native64' else 128
        r=np.mean(x['ranks']) if student and 'ranks' in x else (128 if kind=='full64' else 64)
        ip=2*p*1024*(4096+2*n+32)
        op=2*p*1024*2048
        # Chunked SSD. Use full chunk size for an upper estimate on intra-chunk matmuls.
        ssd=2*p*(64*(2048+r)+2*2048*r)
        rot=4*p*n*r if kind=='bass64' else 0
        conv=2*p*4*(2048+2*n)
        return 48*((ip+ssd+conv)*(3 if student else 1)+(op+rot)*(2 if student else 1))+head*(2 if student else 1)
    return (flop('full64',False)+flop(x['layout'],True))/1e12


def capture(raw):
    ans={}
    for task in ['color','number']:
        table={}
        for k,x in raw.items():
            if not k.endswith('Cap'):
                continue
            rr=[r for r in x['rows'] if r['task']==task]
            assert [r['i'] for r in rr]==list(range(192))
            bad=[];sw=[];acc=[]
            for r in rr:
                a,b,c,d=[r['logp'][h][0]-r['logp'][h][1] for h in 'ABXY']
                bad.append([a<0,c<0] if r['random_sign']>0 else [b>0,d>0])
                sw.append([a>0 and b<0,c>0 and d<0])
                acc.append([((a>0)+(b<0))/2,((c>0)+(d<0))/2])
            y=np.array(bad,dtype=int)
            table[k]=y[:,1]-y[:,0]
            ans[k+'.'+task]=dict(bad=y.sum(0).tolist(),switch=np.sum(sw,0).tolist(),
                                  accuracy=[interval(col) for col in np.array(acc).T],
                                  increase=interval(table[k]))
        if 'full64Cap' not in table:
            continue
        for k,ref in [('native64Cap','full64Cap'),('bass64Cap','full64Cap'),
                      ('native96Cap','full96Cap'),('bass96Cap','full96Cap')]:
            if not (k in table and ref in table):
                continue
            d=table[k]-table[ref]
            gen=np.random.default_rng(135902)
            b=np.concatenate([d[gen.integers(0,len(d),(1000,len(d)))].mean(1) for _ in range(100)])
            ans[k+'.'+task]['interaction']=[d.mean(),*np.quantile(b,[.0125,.9875]).tolist()]
    return ans


def exchange(raw):
    out={}
    for task in ['color','number','relation']:
        impact={}
        for k,x in raw.items():
            if not k.endswith('Move'):
                continue
            rr=[r for r in x['rows'] if r['task']==task]
            assert [r['i'] for r in rr]==list(range(128))
            z=np.array([[r['logp'][s][0]-r['logp'][s][1] for s in
                         ['neutral','early','late']] for r in rr])
            n,e,l=(z<=0).astype(int).T
            impact[k]=l-e
            out[k+'.'+task]=dict(wrong=[int(x.sum()) for x in (n,e,l)],ties=int((z==0).sum()),
                margin_mean=z.mean(0).tolist(),margin_quartiles=np.quantile(z,[.25,.5,.75],axis=0).tolist(),
                early_thin_positive=int(sum((z[:,1]>0)&(z[:,1]<=1))),
                new_errors=int(sum((e==0)&(l==1))),rescued=int(sum((e==1)&(l==0))),
                neutral_wrong_late=float(z[l==1,0].mean()) if l.any() else None,
                neutral_correct_late=float(z[l==0,0].mean()) if (l==0).any() else None,
                early_to_late=interval(l-e),margin_loss=interval(z[:,1]-z[:,2]),
                accuracy=[interval(1-x) for x in (n,e,l)])
        if 'full64Move' not in impact:
            continue
        for k in ['native64Move','bass64Move','carryMove','ghost130Move']:
            if k not in impact:
                continue
            ref={'carryMove':'ordinaryMove','ghost130Move':'orig130Move'}.get(k,'full64Move')
            if ref not in impact:
                continue
            v=impact[k]-impact[ref]
            gen=np.random.default_rng(135952)
            b=np.concatenate([v[gen.integers(0,len(v),(1000,len(v)))].mean(1) for _ in range(100)])
            out[k+'.'+task]['effect']=[v.mean(),*np.quantile(b,[.05/6,1-.05/6]).tolist()]
    return out


def summarize(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    jobs={};raw={};spans=[]
    for p in sorted(root.glob('transfer-*/*.json')):
        if p.name.startswith('_'):
            continue
        x=json.loads(p.read_text())
        meta=json.loads(p.with_name('_'+p.name).read_text())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['sha256']
        assert p.stem==x['role'] and p.stem not in raw
        raw[p.stem]=x
        a,b=[datetime.fromisoformat(meta[k].replace('Z','+00:00')).timestamp() for k in ('start','end')]
        spans.append((a,b))
        jobs[p.stem]=dict(queue=p.parent.name,seconds=b-a,sha256=meta['sha256'],
            **{k:v for k,v in x.items() if k not in ('rows','curve','qa','natural','lengths','development_nll')})
    def write(f,data):
        (dest/f).write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n')
    bound=sorted({i for span in spans for i in span})
    wall=sum(b-a for a,b in zip(bound,bound[1:]) if any(x<=a and y>=b for x,y in spans))
    write('cost.json',dict(arms=jobs,process_s=sum(b-a for a,b in spans),busy_wall_s=wall,
        span_s=max(bound)-min(bound),queues=[json.loads(p.read_text()) for p in sorted(root.glob('transfer-*/_summary.json'))]))
    base={};train={};patch={};paths={};challenge={};pairs={}
    for k,x in raw.items():
        rr=x['rows']
        if k.endswith(('Cap','Move')):
            continue
        if k.endswith('Patch'):
            patch[k]=patches(rr)
        elif k.endswith('Path'):
            paths[k]=rr
        elif 'natural' in x:
            p=np.array(x['natural']).reshape(-1,4,2)
            a,b,c,d=(p[:,:,0]-p[:,:,1]).T
            challenge[k]=dict(n=len(a),correct=int(sum(a>0)),altered=int(sum(b<0)),
                unrelated=int(sum(c>0)),empty=int(sum(d>0)),switch=int(sum((a>0)&(b<0))),
                contrast=interval(a-b),equal_lengths=int(sum(t[2]==t[3] for t in x['lengths'])),
                synthetic={'.'.join(map(str,g)):metrics(rows) for g,rows in groups(rr,['task','wrap']).items()})
        elif 'qa' in x:
            t={task:metrics(rows) for (task,),rows in groups(rr,['task']).items()}
            t.update(qa=np.mean(x['qa'],0).tolist(),nll=np.mean(x['development_nll']))
            if 'curve' in x:
                curve=np.array(x['curve'])
                t.update(proxy_TFLOPs=estimate(x),eligible=int(sum(curve[:,2])),
                         means16=curve.reshape(4,16,6).mean(1).tolist())
            train[k]=t
        else:
            fields=['task','gap','lead','rival','para'] if k.endswith('Pos') else [
                'task','load','gap','related','updates']
            base[k]={'.'.join(map(str,g)):metrics(rows) for g,rows in groups(rr,fields).items()}
    for k in train:
        for task in ('color','number','relation'):
            target=lambda role:[r for r in raw[role]['rows'] if r['task']==task]
            pairs[k+'.'+task]=paired(target('native64_carry'),target(k))
    arms=[x for x in raw.values() if 'curve' in x]
    assert len({(x['params'],x['teacher_sha'],x['teacher_positions'],x['supervised'],x['schedule']) for x in arms})==1
    diff={}
    for k,x in raw.items():
        if not k.endswith('Pos'):
            continue
        for task in ('color','number'):
            def cells(model):
                return [switches(rr) for (name,*_),rr in groups(raw[model]['rows'],['task','gap','lead','rival','para']).items() if name==task]
            a,b,c,d,e,f=cells(k)
            u,v,w,xx,y,z=cells('full64Pos')
            diff[k+'.'+task]=dict(gap=interval(b-a),lead=interval(a-c),rival=interval(a-d),
                both=interval(a-e),interaction=interval((a-e)-(u-y)),wrap=interval(f-a))
    write('discovery.json',base)
    write('position-effects.json',diff)
    write('interventions.json',patch)
    write('read-paths.json',pathstudy(paths))
    write('training.json',dict(arms=train,carry_minus_other=pairs))
    write('challenge.json',challenge)
    write('capture.json',capture(raw))
    write('exchange.json',exchange(raw))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('receipts',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    summarize(args.receipts,args.destination)
