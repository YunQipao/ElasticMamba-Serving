"""Matched query-order and intermediate-answer controls from a cloned prefix."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba,checkpoint
from .phase6_cache import cached_forward,clone
from .phase6_data import bank
from .phase6_functional import margin


@torch.inference_mode()
def measure(model,cases,tok,device):
    lines=[]
    newline=torch.tensor(tok.encode("\n",add_special_tokens=False).ids)
    neutral=torch.tensor(tok.encode(" Routine documents were set aside. "*30,add_special_tokens=False).ids)
    unrelated=tok.encode(" perhaps",add_special_tokens=False).ids
    if len(unrelated)!=1:
        raise ValueError("unrelated response must use one token")
    for c in cases:
        family=int(c.key.split(":")[1])
        first,target=(c.query,c.unchanged_query) if family%2 else (c.unchanged_query,c.query)
        assert first.gold!=target.gold
        _,past=cached_forward(model,c.prefix[None].to(device))
        category=c.key.split(":")[0]
        first_logits,_=cached_forward(model,first.tokens[None].to(device),clone(past))
        freely_generated=int(first_logits[0].argmax())
        wrong=next(t for t in range(len(first.choices)) if t not in (first.gold,target.gold))
        def prepend(answer):
            return torch.cat((first.tokens,torch.tensor([answer]),newline,target.tokens))
        controls={
            "direct":target.tokens,
            "empty-first":torch.cat((first.tokens,newline,target.tokens)),
            "correct-first":prepend(first.choices[first.gold]),
            "wrong-first":prepend(first.choices[wrong]),
            "unrelated-answer":prepend(unrelated[0]),
            "length-matched-neutral":torch.cat((neutral[:len(first.tokens)+1+len(newline)],target.tokens)),
            "free-greedy-one-token":prepend(freely_generated),
        }
        ids=torch.nn.utils.rnn.pad_sequence(list(controls.values()),batch_first=True)
        ids=F.pad(ids,(0,(-ids.size(1))%16)).to(device)
        stops=torch.tensor([len(x)-1 for x in controls.values()],device=device)
        outputs,_=cached_forward(model,ids,clone(past,len(ids)),positions=stops,
                                 choices=torch.tensor(target.choices,device=device))
        for label,tokens,scores in zip(controls,controls.values(),outputs):
            lines.append({"family":c.key,"domain":category,"condition":label,"order":family%2,
                          "correct":int(scores.argmax())==target.gold,"margin":float(margin(scores,target.gold)),
                          "suffix_tokens":len(tokens),
                          "free_first_correct":freely_generated==first.choices[first.gold]})
    return lines


def reports(data):
    rng=np.random.default_rng(63997)
    out={}
    for name,rows in data.items():
        cond={}
        for row in rows:
            cond.setdefault(row["condition"],{})[row["family"]]=row
        base=cond["direct"]
        summary={}
        for test,items in cond.items():
            delta=np.array([int(items[key]["correct"])-int(base[key]["correct"]) for key in base])
            md=np.array([items[k]["margin"]-base[k]["margin"] for k in base])
            boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
            summary[test]={"n":len(delta),"accuracy":sum(v["correct"] for v in items.values())/len(items),
                           "delta":float(delta.mean()),"mean_margin_delta":float(md.mean()),
                           "ci":[float(np.quantile(boot,.05/48)),float(np.quantile(boot,1-.05/48))],
                           "domains":{k:sum(v["correct"] for v in items.values() if v["domain"]==k)
                                      for k in ("color","number","relationship")},
                           "order":{str(k):sum(v["correct"] for v in items.values() if v["order"]==k) for k in (0,1)}}
        out[name]=summary
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","ghost","mixed","future","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--families",type=int,default=16)
    p.add_argument("--device",default="mps")
    p.add_argument("--role",choices=("sequence","sequence_capable"),default="sequence")
    a=p.parse_args()
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,a.device)
    order=coordinates(a.ghost,112)
    cases=list(bank(tok,a.role,a.families))
    result={}
    started=time.perf_counter()
    for name,adapter in (("Full",None),("Ghost112",None),("Phase5Mixed",a.mixed),("Phase5Future",a.future)):
        model=ReferenceMamba(weights,count,None if name=="Full" else order)
        if adapter:
            for layer in model.layers:
                layer.adapt_bc()
            loaded=model.load_state_dict(torch.load(adapter,weights_only=True,map_location="cpu"),strict=False)
            if loaded.unexpected_keys or any("adapted" in k for k in loaded.missing_keys):
                raise ValueError(loaded)
            for layer in model.layers:
                layer.merge_bc()
        rows=measure(model,cases,tok,a.device)
        result[name]=rows
        emit(a.output/(name+".json"),rows)
        print(name,flush=True)
    emit(a.output/"summary.json",{"conditions":reports(result),"role":a.role,"seconds":time.perf_counter()-started})


if __name__=="__main__":
    main()
