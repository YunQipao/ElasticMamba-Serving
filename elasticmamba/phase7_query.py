"""Physical single-boundary compression and full-sequence preselected tiers."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba,checkpoint
from .phase6_cache import clone
from .phase6_functional import margin
from .phase7_cache import Cache,cached_forward
from .phase7_data import bank


def importance(model,q,history,device):
    initial=clone(history)
    leaves={i:x.state.requires_grad_() for i,x in enumerate(initial)}
    reads={}
    ids=q.tokens[None].to(device)
    choices=torch.tensor(q.choices,device=device)
    logits,_=cached_forward(model,ids,initial,states=leaves,capture_read=reads,choices=choices)
    guess=int(logits.detach().argmax())
    predicted=torch.autograd.grad(margin(logits,guess).sum(),tuple(leaves.values()),retain_graph=guess!=q.gold)
    finish=clock(device)
    oracle=predicted if guess==q.gold else torch.autograd.grad(margin(logits,q.gold).sum(),tuple(leaves.values()))
    return logits.detach(),[x.detach() for x in predicted],[x.detach() for x in oracle],reads,finish


def basis_family(history,grad,reads,family,rank):
    result=[]
    for i,(cache,vector) in enumerate(zip(history,grad)):
        g=vector.reshape(-1,vector.shape[-1])
        x=cache.state.reshape(-1,cache.state.shape[-1])
        if family=="joint-coord":
            key=(g*x).sum(0).abs()
            q=torch.eye(g.shape[1],device=g.device)[:,key.topk(rank).indices]
        elif family=="tail":
            c=reads[i][0,-4:]
            q=torch.linalg.eigh((c.T@c).cpu()).eigenvectors[:,-rank:].to(g.device)
        else:
            _,q=torch.linalg.eigh((g.T@g).cpu())
            q=q.to(g.device)
            if family=="joint-basis":
                key=((x@q)*(g@q)).sum(0).abs()
                q=q[:,key.topk(rank).indices]
            else:
                q=q[:,-rank:]
        result.append(q.contiguous())
    return result


def compact(cache,bases):
    return [Cache(x.conv,x.state@q) for x,q in zip(cache,bases)]


def clock(device):
    if device=="cuda":torch.cuda.synchronize()
    if device=="mps":torch.mps.synchronize()
    return time.perf_counter()


@torch.no_grad()
def evaluate(model,tok,gorders,bass,device,counts):
    out=[]
    calibration=list(bank(tok,"calibration",4))
    methods=("GHOST","BASS")
    hit={}
    if gorders is not None and bass is not None:
        for rank in (96,112):
            b={"GHOST":[torch.eye(128,device=device)[:,o[:rank]].contiguous() for o in gorders],
               "BASS":[q[:,:rank].contiguous() for q in bass]}
            for c in calibration:
                ids=torch.cat((c.prefix,c.query.tokens))[None].to(device)
                for method in methods:
                    z,_=cached_forward(model,ids,bases=b[method],choices=torch.tensor(c.query.choices,device=device))
                    key=c.query.field,rank,method
                    hit[key]=hit.get(key,0)+int(int(z.argmax())==c.query.gold)
    for c in bank(tok,"confirmation",counts,mixed=True):
        with torch.no_grad():
            start=clock(device)
            _,history=cached_forward(model,c.prefix[None].to(device))
            prefill=clock(device)-start
        for q in (c.query,c.alternatives[-1]):
            ids=q.tokens[None].to(device)
            opts=torch.tensor(q.choices,device=device)
            start=clock(device)
            with torch.enable_grad():
                logits,grad,truth,read,finish=importance(model,q,history,device)
            probe=finish-start
            with torch.no_grad():
                if not out:
                    identity=[torch.eye(x.state.size(-1),device=device) for x in history]
                    checked,_=cached_forward(model,ids,compact(history,identity),bases=identity,choices=opts)
                    if not torch.allclose(checked,logits,atol=.002,rtol=.0002) or (checked-logits).norm()>2e-5*logits.norm():
                        raise RuntimeError("full-rank cache projection identity failed")
            row={"family":c.key,"far":q.far,"prefill_s":prefill,"probe_s":probe,
                 "full_correct":int(logits.argmax())==q.gold,"candidates":{}}
            for rank in (96,112):
                if gorders is not None and bass is not None:
                    fixed={"GHOST":[torch.eye(128,device=device)[:,o[:rank]].contiguous() for o in gorders],
                           "BASS":[b[:,:rank].contiguous() for b in bass]}
                    picked=max(methods,key=lambda k:hit.get((q.field,rank,k),0))
                    for name in (*methods,"query-routed"):
                        tier=fixed[picked if name=="query-routed" else name]
                        start=clock(device)
                        z,st=cached_forward(model,torch.cat((c.prefix,q.tokens))[None].to(device),bases=tier,choices=opts)
                        row["candidates"][f"{name}-permanent-{rank}"]={"correct":int(z.argmax())==q.gold,"elapsed_s":clock(device)-start,
                                  "cache_bytes":sum(x.state.nbytes+x.conv.nbytes for x in st)}
                else:
                    fixed={}
                for name in (*fixed,"tail","grad","joint-coord","joint-basis","oracle"):
                    start=clock(device)
                    bases=fixed.get(name)
                    if bases is None:
                        bases=basis_family(history,truth if name=="oracle" else grad,read,name,rank)
                    built=clock(device)-start
                    start=clock(device)
                    compressed=compact(history,bases)
                    mapped=clock(device)-start
                    start=clock(device)
                    z,_=cached_forward(model,ids,compressed,bases=bases,choices=opts)
                    replay=clock(device)-start
                    row["candidates"][f"{name}-boundary-{rank}"]={"correct":int(z.argmax())==q.gold,"basis_s":built,
                        "map_s":mapped,"replay_s":replay,"basis_bytes":sum(b.nbytes for b in bases),
                        "cache_bytes":sum(x.state.nbytes+x.conv.nbytes for x in compressed)}
            out.append(row)
        print(c.key,flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","tokenizer","output"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("ghost","bass"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--families",type=int,default=8)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,a.device)
    model=ReferenceMamba(weights,count)
    g=coordinates(a.ghost,112) if a.ghost else None
    if g is not None:
        # Complete the GHOST order so either real prefix can be projected.
        g=[torch.tensor(x,device=a.device) for x in g]
    b=[q.to(a.device) for q in torch.load(a.bass,map_location="cpu",weights_only=True)["q_dt"]] if a.bass else None
    emit(a.output/"scores.json",evaluate(model,tok,g,b,a.device,a.families))


if __name__=="__main__":
    main()
