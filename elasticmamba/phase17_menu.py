"""Bounded menu, no retraining. Dev rules are fixed in the input manifest."""
import time
import json
from pathlib import Path
import torch
from .phase15_binding import setup,save,CachedTokenizer
from .phase17_engine import build,Session,sha256
from .phase17_run import evaluate


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,info=build(a)
    tok=CachedTokenizer(a.tok)
    choices=Path(a.arm)
    groups=json.loads(choices.read_text())
    groups.update({'band'+str(j):list(range(j*16,(j+1)*16)) for j in range(3)})
    plans={k:['i8' if j in layers else 'i4' for j in range(48)] for k,layers in groups.items()}
    plans['i2']='i2'
    if not a.role.endswith('full'):
        plans={'i4':'i4'}
    rows=[]
    if all(v['pass'] for v in info['gates']):
        for name,plan in plans.items():
            e=Session(m,plan,16)
            gate=e.gate()
            print(name,gate,flush=True)
            assert gate['finite'] and not gate['neq'] and not gate['restart']
            rows.append(dict(kind=name,gate=gate,cost=e.cost,rows=evaluate(e,tok,171201,32)))
            del e
            torch.cuda.empty_cache()
    save(a,t,dict(**info,rows=rows,seed=171201,choices=sha256(choices)))


if __name__=='__main__':
    main()
