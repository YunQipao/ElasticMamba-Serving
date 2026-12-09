"""Run matched fixed BASS controls for the wider checkpoint."""
import argparse
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba,checkpoint
from .phase7_cache import cached_forward
from .phase7_data import bank
from .phase7_query import compact


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","bass","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="mps")
    a=p.parse_args()
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,a.device)
    model=ReferenceMamba(weights,count)
    basis=torch.load(a.bass,weights_only=True,map_location="cpu")["q_dt"]
    maps={n:[q[:,:n].to(a.device) for q in basis] for n in (96,112)}
    out=[]
    started=time.perf_counter()
    for c in bank(tok,"confirmation",6,mixed=True):
        _,cache=cached_forward(model,c.prefix[None].to(a.device))
        for q in (c.query,c.alternatives[-1]):
            ids=q.tokens[None].to(a.device)
            opts=torch.tensor(q.choices,device=a.device)
            full,_=cached_forward(model,ids,cache,choices=opts)
            row={"family":c.key,"far":q.far,"full_correct":int(full.argmax())==q.gold,"candidates":{}}
            for n,bases in maps.items():
                state=compact(cache,bases)
                z,_=cached_forward(model,ids,state,bases=bases,choices=opts)
                row["candidates"][f"BASS-boundary-{n}"]={"correct":int(z.argmax())==q.gold,
                    "basis_bytes":sum(q.nbytes for q in bases),"cache_bytes":sum(x.state.nbytes+x.conv.nbytes for x in state)}
            out.append(row)
    emit(a.output/"scores.json",out)
    emit(a.output/"runtime.json",{"seconds":time.perf_counter()-started})


if __name__=="__main__":
    main()
