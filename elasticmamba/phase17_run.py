"""Paired four-question probes. No query text or targets in receipts."""
import gc
import time
import torch
from .phase15_binding import setup, save, CachedTokenizer
from .phase16_run import inputs
from .phase17_engine import build,Session


def evaluate(e,tok,seed,n,fields=('color','number'),gap=32,leading=0,steps=None):
    rows=[]
    for field in fields:
        for j in range(0,n,len(e.x)//8):
            h,x,y=inputs(tok,field,seed,j,len(e.x)//8,gap,'base')
            z=torch.cat([h,x,y[:,:-1]],1)
            if leading:
                from .phase15_binding import encode
                v=encode(tok,' A copy of the record was kept on the desk.'*1024)[:leading]
                z=torch.cat([z.new_tensor(v)[None].expand(len(z),-1),z],1)
            offset=z.size(1)-(steps or (x.size(1)+y.size(1)-1))
            assert offset>=4
            e.reset(z[:,:offset])
            scores=[]
            for i,col in enumerate(z[:,offset:].T,start=offset):
                logits=e(col)
                pos=i+y.size(1)-z.size(1)
                if pos>=0:
                    scores.append(logits.log_softmax(-1).gather(1,y[:,pos:pos+1]))
            rows.append(dict(field=field,i=j,steps=z.size(1)-offset,pre=offset,gap=gap,
                             s=torch.stack(scores).mean(0).reshape(-1,4,2).tolist()))
    return rows


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    tok=CachedTokenizer(a.tok)
    model,info=build(a)
    full=a.role.endswith('full')
    n,seed,b=8,171101,16
    kinds=['f32','f16','bf','i8','e4','i4','sq41','sq48','sq88']
    if a.mode=='confirm':
        n,seed,b=96,171201,32
        kinds=['f32','f16','i8','i4','e4','sq48'] if full else ['f32','f16','i8']
    if a.mode=='floor':
        n,seed,b=32,171201 if a.role.endswith('Pfull') else 171301,16
        kinds=['tern'] if a.role.endswith('Pfull') else (['tern','i2'] if full else ['i4'])
    if a.mode=='row':
        n,seed,b=96,171201,32
        kinds=['sq41r']
    if a.mode=='window':
        n,seed,b=96,171201,32
        kinds=['rp','sq88','sq41','sq81']
    if a.mode=='rep':
        n,seed=32,171301
        kinds=['f32','f16','i8','i4','sq48'] if full else ['f32','f16','i8']
    if a.mode=='legacy':
        seed=162201
        kinds=['f32','f16']
    if a.mode=='menu':
        n,seed=32,171201
        kinds=['f32','f16','i8','i4']
    if a.mode=='screen':
        kinds=['f32','f16','i8','i4']
    out=[]
    if all(v['pass'] for v in info['gates']):
        for kind in kinds:
            start=time.monotonic()
            e=Session(model,kind,b)
            g=e.gate()
            print(kind,e.cost,g,flush=True)
            rows=evaluate(e,tok,seed,n) if not(g['neq'] or g['restart']) and g['finite'] else []
            out.append(dict(kind=kind,cost=e.cost,gate=g,rows=rows,elapsed=time.monotonic()-start))
            print('Done',kind,round(out[-1]['elapsed'],1),flush=True)
            del e
            gc.collect()
            torch.cuda.empty_cache()
    save(a,t,dict(**info,rows=out,seed=seed,n=n,reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
