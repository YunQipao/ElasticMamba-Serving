"""All scores are paired. Inference uses real compact recurrent slots."""
import time
import torch
from .phase15_binding import setup, save, load, family, encode, CachedTokenizer
from .phase7_cache import cached_forward
from .phase16_core import Engine, slots, costs, unpack, step
from .checkpoint_gate import fp32_distance, passes


def inputs(tok,field,seed,lo,n,gap,style):
    rows=[family(tok,field,i,seed,style,4,6,1) for i in range(lo,lo+n)]
    fill=encode(tok,' A copy of the record was kept on the desk.'*200)[:gap]
    assert len(fill)==gap
    batch=[(r['h'][flip],fill+r['q'][j],r['v'][k]) for r in rows
           for flip in (0,1) for j in (0,1) for k in (0,1)]
    return [torch.tensor(v,device='cuda') for v in zip(*batch)]


def gate(m,q,e,h,x,cache):
    y,ref=cached_forward(m,torch.cat((h,x),1),bases=q)
    e.reset(cache)
    alt=slots(m,cache,e.kind)
    for t in x.T:
        z=e(t)
        raw=step(m,q,alt,e.kind,t)
    def cmp(y,z,ref,actual):
        pairs=[(z,y)]+[(getattr(u,k),getattr(v,k)) for u,v in zip(actual,ref) for k in ('conv','state')]
        g=[fp32_distance(u,v) for u,v in pairs]
        return [len(g),sum(not passes(l) for l in g),max(l['max_abs'] for l in g),
                max(l['relative_l2'] for l in g),int(passes(g[0]))]
    return dict(graph=cmp(raw,z,unpack(alt),unpack(e.buf)),
                whole=cmp(y,z,ref,unpack(e.buf)) if e.kind=='f32' else None)


def run(m,q,eng,mode,h,x,tgt,cache):
    eng.reset(cache)
    if mode in ('once','period'):
        eng.roundtrip()
    parts=[]
    for j,v in enumerate(torch.cat((x,tgt[:,:-1]),1).T):
        y=eng(v)
        if mode=='period' and (j+1)%16==0:
            eng.roundtrip()
        if j>=x.shape[1]-1:
            idx=j+1-x.shape[1]
            parts.append(y.log_softmax(-1).gather(1,tgt[:,idx:idx+1]))
    return torch.cat(parts,1).mean(-1).reshape(-1,4,2).tolist()


def sizes(xs):
    return sum({v.untyped_storage().data_ptr():v.untyped_storage().nbytes() for v in xs}.values())


@torch.inference_mode()
def main():
    a=setup()
    start=time.monotonic()
    m,q=load(a)
    tok=CachedTokenizer(a.tok)
    n,seed,gap=4,162101,32
    kinds=['f32','once','period','f16','b16','i8','e4']
    if a.mode=='main':
        n,seed=128,162201
        kinds=kinds[:4] if a.role.endswith('full') else ['f32']
    if a.mode=='axis':
        n,seed=8,162201
        kinds=['f32','f16','i8'] if not a.role.endswith('full') else ['b16','i8','e4']
    if a.mode=='old':
        n,seed,gap=24,152201,0
        kinds=['f32','once'] if a.role.endswith('full') else ['f32']
    if a.mode=='long':
        n,seed,gap=1,162301,2048
        kinds=['f32','once','period','f16'] if a.role.endswith('full') else ['f32']
    if a.mode=='post':
        n,seed=4,162401
        kinds=['f32','f16','i8']
    rows=[]
    for kind in kinds:
        t=time.monotonic()
        eng=None
        for field in ('color','number'):
            cases=[(gap,'base')] if a.mode!='long' else [(128,'same'),(512,'update'),(2048,'base')]
            for gap,style in cases:
                for lo in range(0,n,4):
                    h,x,tgt=inputs(tok,field,seed,lo,min(4,n),gap,style)
                    _,cache=cached_forward(m,h,bases=q)
                    g=None
                    if eng is None:
                        eng=Engine(m,q,cache,'f32' if kind in ('once','period') else kind)
                        boundary=costs(slots(m,cache,'f16')) if kind in ('once','period') else eng.cost
                    if lo==0 and field=='color' and gap<=128 and kind=='f32':
                        g=gate(m,q,eng,h,x,cache)
                    s=run(m,q,eng,kind,h,x,tgt,cache)
                    rows.append(dict(field=field,kind=kind,style=style,i=lo,s=s,cost=eng.cost,
                                     boundary=boundary,g=g,gap=gap,steps=x.size(1)+tgt.size(1)-1,
                                     prefix=h.size(1),b=len(h)))
                    if lo%32==0:
                        print(field,kind,gap,lo,g,eng.cost,round(time.monotonic()-t,2),flush=True)
                    del cache
        del eng
        torch.cuda.empty_cache()
    save(a,start,dict(rows=rows,seed=seed,n=n,basis_bytes=sizes(q or []),
                     weights=sizes(list(m.buffers())+list(m.parameters())),reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
