"""Installed mamba_ssm SSU. Keep Paired P10 projections and float compute."""
from importlib import metadata
import time
from .phase15_binding import setup,save,load,CachedTokenizer
from .phase16_run import inputs,run
from .phase7_cache import cached_forward
from .phase16_core import Engine,unpack
from .phase7_native_language import sha256
from .checkpoint_gate import passes,fp32_distance
import torch


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,q=load(a)
    tok=CachedTokenizer(a.tok)
    rows=[]
    for kind in ['f32','f16','b16']:
        e=None
        for field in ('color','number'):
            for lo in (0,2,4,6):
                h,x,tgt=inputs(tok,field,162201,lo,2,32,'base')
                _,cache=cached_forward(m,h,bases=q)
                if e is None:
                    e=Engine(m,q,cache,kind,True)
                metrics=None
                if kind=='f32':
                    e.reset(cache)
                    for j in x.T:
                        y=e(j)
                    z,ref=cached_forward(m,torch.cat([h,x],1),bases=q)
                    g=[fp32_distance(y,z)]+[fp32_distance(getattr(r,k),getattr(s,k))
                        for r,s in zip(unpack(e.buf),ref) for k in ('state','conv')]
                    metrics=[len(g),sum(not passes(v) for v in g),max(v['max_abs'] for v in g),
                             max(v['relative_l2'] for v in g),int(passes(g[0]))]
                    del ref
                s=run(m,q,e,kind,h,x,tgt,cache)
                rows.append(dict(k=kind,field=field,lo=lo,s=s,g=metrics,cost=e.cost))
                del cache
            print(kind,field,flush=True)
        del e
    dist=metadata.distribution('mamba_ssm')
    save(a,t,dict(rows=rows,version=dist.version,
              op=sha256(dist.locate_file('mamba_ssm/ops/triton/selective_state_update.py'))))


if __name__=='__main__':
    main()
