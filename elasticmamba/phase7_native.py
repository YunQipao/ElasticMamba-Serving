"""Matched progressive state recovery with a fixed number of trainable rows."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase4_data import new_documents
from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba,checkpoint
from .phase6_counterfactual import evaluate,indexed
from .phase7_data import bank
from .pilot_data import book_tokens


def adapt(model,previous=None):
    # Always the first 112 rows of each B/C lane. Complements are frozen.
    for i,layer in enumerate(model.layers):
        def fixed(name,start):
            original=getattr(layer,name)
            old=layer.rank
            select=lambda offset: slice(start+offset,start+offset+112)
            new=torch.cat((original[select(0)],original[select(old)])).clone()
            if previous is not None:
                new.copy_(previous[i].adapted[name].detach())
            return nn.Parameter(new)
        for name,start in (("w_in",2*layer.width),("w_conv",layer.width),("conv_bias",layer.width)):
            layer.adapted[name]=fixed(name,start)
        layer.effective=_make_effective(layer)


def _make_effective(layer):
    def effective(name,start):
        base=getattr(layer,name)
        adapter=layer.adapted[name] if name in layer.adapted else None
        if adapter is None:
            return base
        n=layer.rank
        b,c=adapter.chunk(2)
        return torch.cat((base[:start],b,base[start+112:start+n],c,base[start+n+112:]))
    return effective


def optimizer(model,source=None):
    result=torch.optim.AdamW(model.parameters(),lr=1e-4)
    if source is not None:
        result.load_state_dict(source.state_dict())
    return result


def sync(device):
    if device=="cuda":torch.cuda.synchronize()
    if device=="mps":torch.mps.synchronize()


def train(a,method,weights,count,orders,teacher,docs,discovery,heldout,corpus,cases):
    rng=np.random.default_rng(72071)
    device=a.device
    initial_rank={"direct":112,"progressive":128,"full-adapt":128}[method]
    def construct(rank):
        return ReferenceMamba(weights,count,[o[:rank] for o in orders])
    model=construct(initial_rank)
    adapt(model)
    opt=optimizer(model)
    sequence=list(corpus.values())
    pick=[(i,k) for i,ids in enumerate(sequence) for k in range(0,len(ids)-129,128)]
    costs={"language":0,"answer_positions":0,"context_positions":0,"teacher_s":0.,"wall_s":0.,
           "trainable_bytes":sum(x.nbytes for x in model.parameters()),"curve":[]}
    start=time.perf_counter()
    for step in range(1,a.steps+1):
        if method=="progressive" and step in (85,341):
            new=construct(120 if step==85 else 112)
            adapt(new,model.layers)
            opt=optimizer(new,opt)
            model=new
        if step%4==0:
            items=[cases[k] for k in rng.integers(len(cases),size=4)]
            queries=[c.alternatives[-1] if (step//4+i)%2 else c.query for i,c in enumerate(items)]
            seq=[]
            for i,(c,q) in enumerate(zip(items,queries)):
                first=c.unchanged_query
                if a.multi and (step//4+i)%2==0 and first.gold!=q.gold:
                    seq.append(torch.cat((c.prefix,first.tokens,torch.tensor([first.choices[first.gold]]),a.newline,q.tokens)))
                else:
                    seq.append(torch.cat((c.prefix,q.tokens)))
            items=seq
            ids,positions,choices=indexed(items,[q.choices for q in queries],device)
            expected=torch.tensor([q.gold for q in queries],device=device)
            forward=lambda m: m(ids,positions=positions,choices=choices)
            costs["answer_positions"]+=4
            costs["context_positions"]+=sum(map(len,items))
        else:
            sample=[pick[k] for k in rng.integers(len(pick),size=4)]
            ids=torch.from_numpy(np.stack([sequence[i][k:k+129] for i,k in sample])).to(device)
            expected=ids[:,1:]
            forward=lambda m: m(ids[:,:-1])
            costs["language"]+=expected.numel()
        sync(device)
        timer=time.perf_counter()
        with torch.no_grad(): target=forward(teacher)
        sync(device)
        costs["teacher_s"]+=time.perf_counter()-timer
        prediction=forward(model)
        ce=F.cross_entropy(prediction.reshape(-1,prediction.size(-1)),expected.reshape(-1))
        kd=F.kl_div(prediction.log_softmax(-1),target.log_softmax(-1),reduction="none",log_target=True).sum(-1).mean()
        loss=.75*ce+.25*kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%64==0:
            costs["curve"].append({"step":step,"rank":model.layers[0].rank,"loss":float(loss.detach())})
            print(method,step,costs["curve"][-1]["loss"],flush=True)
        del prediction,target,ce,kd,loss
        if step in (84,680,a.steps):
            sync(device)
            costs["wall_s"]=time.perf_counter()-start
            frozen=construct(128 if method=="full-adapt" else 112)
            adapt(frozen,model.layers)
            for layer in frozen.layers:
                layer.merge_bc()
            name=f"{method}-{step}"
            emit(a.output/f"{name}-training.json",costs)
            emit(a.output/f"{name}-discovery.json",evaluate(frozen,discovery,docs,device))
            if step==a.steps:
                emit(a.output/f"{name}-confirm.json",evaluate(frozen,heldout,docs,device))
                torch.save({k:v.detach().cpu() for k,v in model.named_parameters()},a.output/f"{name}.pt")
            del frozen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","tokenizer","books","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--ghost",type=Path)
    p.add_argument("--bass-order",type=Path)
    p.add_argument("--multi",action="store_true")
    p.add_argument("--steps",type=int,default=2732)
    p.add_argument("--methods",nargs="+",choices=("direct","progressive","full-adapt"),default=("direct","progressive","full-adapt"))
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,a.device)
    teacher=ReferenceMamba(weights,count)
    if a.ghost:
        truncated=coordinates(a.ghost,112)
        orders=[rows+sorted(set(range(128))-set(rows)) for rows in truncated]
    elif a.bass_order:
        inherited=torch.load(a.bass_order,weights_only=True,map_location="cpu")
        orders=[(v.square() * s.clamp_min(0)).sum(-1).argsort(descending=True).tolist()
                for v,s in zip(inherited["q_dt"],inherited["singular_values_dt"])]
        truncated=[o[:112] for o in orders]
    else:
        p.error("a frozen coordinate source is required")
    docs,meta=new_documents(tok,a.books,[2890,42536,17144,573,1251,34480],71971,length=128)
    corpus,hashes=book_tokens(a.books,tok,"train")
    discovery=list(bank(tok,"discovery",12,mixed=True))
    confirm=list(bank(tok,"confirmation",32,mixed=True))
    cases=list(bank(tok,"train",240,mixed=True))
    newline=torch.tensor(tok.encode("\n",add_special_tokens=False).ids)
    a.newline=newline
    emit(a.output/"metadata.json",{"books":meta,"train_sha":hashes,"steps":a.steps,"multi":a.multi,"layout":"GHOST" if a.ghost else "BASS coordinate approximation"})
    emit(a.output/"Full-confirm.json",evaluate(teacher,confirm,docs,a.device))
    emit(a.output/"Ghost-confirm.json",evaluate(ReferenceMamba(weights,count,truncated),confirm,docs,a.device))
    emit(a.output/"Full-discovery.json",evaluate(teacher,discovery,docs,a.device))
    emit(a.output/"Ghost-discovery.json",evaluate(ReferenceMamba(weights,count,truncated),discovery,docs,a.device))
    for method in a.methods:
        train(a,method,weights,count,orders,teacher,docs,discovery,confirm,corpus,cases)


if __name__=="__main__":
    main()
