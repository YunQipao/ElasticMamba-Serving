"""Bounded same-item L2 sensitivity on last 16 history positions + cue."""
import time
import torch
from .phase16_behavior import panel
from .phase16_core import Engine
from .phase7_cache import cached_forward
from .phase15_binding import setup,save,load,CachedTokenizer


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,q=load(a)
    tok=CachedTokenizer(a.tok)
    rows=[]
    ten=lambda x:torch.tensor(x,device=a.device)
    for seed in (161104,161201):
        for field in ('color','number'):
            for i in range(32):
                items=panel(tok,field,i,seed)
                cut=(112,192)[(i//2)%2]-16
                xs=[(ctx,v) for ctx,vs in items for v in vs]
                _,cache=cached_forward(m,ten([x[:cut] for x,_ in xs]),bases=q)
                if not rows:e=Engine(m,q,cache,'f16')
                e.reset(cache)
                del cache
                seq=[x[cut:]+v for x,v in xs]
                mx=max(map(len,seq))
                mat=ten([s+[0]*(mx-len(s)) for s in seq])
                pos=ten([len(x)-cut-1 for x,_ in xs])
                num=len(xs[0][1])
                assert all(len(v)==num for x,v in xs)
                values=mat.new_zeros(len(xs),dtype=torch.float)
                for j,u in enumerate(mat[:,:-1].T):
                    logits=e(u)
                    s=logits.log_softmax(-1).gather(1,mat[:,j+1,None]).squeeze(1)
                    values+=s*((j>=pos)&(j<pos+num))
                rows.append(dict(seed=seed,field=field,i=i,s=(values/num).view(10,2).tolist()))
            print(seed,field,time.monotonic()-t,flush=True)
    save(a,t,dict(rows=rows,cost=e.cost,reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
