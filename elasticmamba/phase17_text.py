"""Continuous teacher forcing. KL compares against the same model, never a different adapter."""
import gc
from pathlib import Path
import time
import torch
from .phase15_binding import setup,save
from .phase17_engine import build,Session,sha256


def documents(a,split):
    import pyarrow as pa
    f=next((a.model.parent.parent/'data/hf').rglob('wikitext-'+split+'.arrow'))
    docs=[]
    for line in pa.ipc.open_stream(str(f)).read_all()['text'].to_pylist():
        if line.startswith(' = ') and not line.startswith(' = ='):
            docs.append([])
        if docs:
            docs[-1].extend(a.tok.encode(line,add_special_tokens=False).ids)
    return docs,sha256(f)


def cohort(a,long=False,split='test'):
    docs,digest=documents(a,split)
    length=8225 if long else 545
    n=8 if long else 32
    selected=[i for i,d in enumerate(docs) if len(d)>=length and (long or len(d)<8225)][:n]
    return torch.tensor([docs[i][:length] for i in selected],device='cuda'),selected,digest


def score(e,x,ref,base,long):
    e.reset(x[:,:32])
    rows=[]
    last=0
    for stop in ([32,128,512,2048,4096,8192] if long else [32,128,512]):
        nll=[]
        dist=[]
        agree=[]
        for i in range(last,stop):
            y=e(x[:,32+i])
            lp=y.log_softmax(-1)
            nll.append(-lp.gather(1,x[:,33+i:34+i]))
            if not long or i>=stop-32:
                if base:
                    ref[i]=lp
                u=ref[i]
                dist.append((u.exp()*(u-lp)).sum(-1))
                agree.append((u.argmax(-1)==lp.argmax(-1)).float())
        rows.append(dict(start=last,end=stop,nll=torch.cat(nll,1).mean(1).tolist(),
                         kl=torch.stack(dist).mean(0).tolist(),
                         top=torch.stack(agree).mean(0).tolist()))
        print(stop,round(sum(rows[-1]['nll'])/len(x),4),flush=True)
        last=stop
    return rows


@torch.inference_mode()
def main():
    t=time.monotonic()
    a=setup()
    model,info=build(a)
    long=a.mode in ('long','extension','tight','rplong')
    ids,idx,digest=cohort(a,long,'validation' if a.mode=='trial' else 'test')
    full=a.role.endswith('full')
    kinds=['f32','f16','i8','i4','e4','sq48','sq88'] if full else ['f32','f16','i8','i4']
    if a.mode=='trial':
        ids,idx=ids[:4],idx[:4]
        kinds=['f32','i4','sq48']
    if a.mode=='ablate':
        kinds=['f32','sq41','sq81','sq48','sq88']
    if long:
        kinds=['f32','f16','i8','i4','sq48'] if full else ['f32','f16','i8']
        if a.mode=='extension':
            kinds=['f32','e4','sq81','sq88','sq41']
    if a.mode=='rplong':
        kinds=['f32','rp']
    if a.mode=='tight':
        kinds=['f32','sq41r'] if full else ['f32','i8']
    rows=[]
    if all(v['pass'] for v in info['gates']):
        for i,x in enumerate(ids.split(8)):
            reference={}
            for k in kinds:
                t0=time.monotonic()
                e=Session(model,k,len(x))
                g=e.gate(steps=33 if k=='rp' else 12)
                print('start',i,k,g,flush=True)
                assert not g['neq'] and not g['restart'] and g['finite']
                rec=score(e,x,reference,k=='f32',long)
                rows.append(dict(k=k,ix=i,gate=g,cost=e.cost,scores=rec,elapsed=time.monotonic()-t0))
                del e
                gc.collect()
            del reference
    save(a,t,dict(**info,rows=rows,articles=idx,digest=digest,reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
