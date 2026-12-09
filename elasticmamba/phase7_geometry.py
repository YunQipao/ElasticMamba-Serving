"""Matched wording and fact perturbations in each model's own state coordinates."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba,checkpoint
from .phase6_cache import clone
from .phase6_data import Query
from .phase6_functional import margin
from .phase7_cache import cached_forward
from .phase7_data import bank

LAYERS=(5,11,17)


def gradient(model,q,history,device):
    initial=clone(history)
    states={i:initial[i].state.requires_grad_() for i in LAYERS}
    ids=q.tokens[None].to(device)
    choices=torch.tensor(q.choices,device=device)
    logits,_=cached_forward(model,ids,initial,states=states,choices=choices)
    vals=torch.autograd.grad(margin(logits,q.gold).sum(),tuple(states.values()))
    return [x[0].flatten(0,1).detach().cpu().double() for x in vals],int(logits.detach().argmax())==q.gold


def projection(x):
    vals,u=torch.linalg.eigh(x.T@x)
    vals=vals.flip(0).clamp_min(0)
    p=vals/vals.sum().clamp_min(1e-24)
    rank={str(k):int((p.cumsum(0)<k/100).sum())+1 for k in (80,90,95)}
    entropy=float((-p*p.clamp_min(1e-30).log()).sum().exp())
    return u[:,-2:],rank,entropy


def pair(a,b):
    qa,ra,ea=projection(a)
    qb,rb,eb=projection(b)
    qa_qb=torch.linalg.svdvals(qa.T@qb).clamp(0,1)
    anorm,bnorm=a.norm().clamp_min(1e-12),b.norm().clamp_min(1e-12)
    cosine=torch.sum(a*b)/(anorm*bnorm)
    _,joint,joint_entropy=projection(torch.cat((a/anorm,b/bnorm)))
    return {"cosine":float(cosine),"overlap2":float(qa_qb.square().mean()),
            "mean_principal_angle_deg":float(qa_qb.acos().mean()*180/math.pi),
            "rank_a":ra,"rank_b":rb,"entropy_rank_a":ea,"entropy_rank_b":eb,
            "joint_rank":joint,"joint_entropy":joint_entropy,"gradient_norms":[float(anorm),float(bnorm)]}


def eq_length(q,count,pad):
    # Left-pad only shorter suffixes. Length matching is reported separately
    # from the unpadded control; the pad is ordinary repeated newline tokens.
    return Query(q.name,torch.cat((torch.full((count-len(q.tokens),),pad),q.tokens)),
                 q.choices,q.gold,q.field,q.far)


def synthetic(tok,count):
    pad=tok.encode("\n",add_special_tokens=False).ids[0]
    for c in bank(tok,"geometry",count):
        for kind,other in (("rephrase",c.paraphrase),("different-fact",c.unchanged_query),
                           ("matched-rephrase",c.paraphrase),("matched-different-fact",c.unchanged_query),
                           ("far",c.alternatives[-1])):
            left=c.query
            if kind.startswith("matched"):
                length=max(len(left.tokens),len(other.tokens))
                left,other=eq_length(left,length,pad),eq_length(other,length,pad)
            yield c.key,c.prefix,kind,left,other


def natural(tok,path,limit,exclude,skip=0):
    data=json.loads(path.read_text())
    count=0
    encode=lambda s:tok.encode(s,add_special_tokens=False).ids
    rng=np.random.default_rng(72663)
    distractors=[encode(" "+name)[0] for name in
                 ("Britain","London","France","England","Spanish","Europe","Germany","Italy","Paris")
                 if len(encode(" "+name)) == 1]
    for article in data["data"][::-1]:
        for paragraph in article["paragraphs"][::-1]:
            options={}
            if any(q["id"] in exclude for q in paragraph["qas"]):
                continue
            for item in paragraph["qas"]:
                variants={a["text"].strip() for a in item["answers"]}
                if len(variants)!=1: continue
                word=encode(" "+next(iter(variants)))
                if len(word)==1:options.setdefault(word[0],item)
            if len(options)<2 or len(encode(paragraph["context"]))>300:
                continue
            target=list(options)[:2]
            decoys=list(dict.fromkeys([*list(options)[2:], *distractors]))
            decoys=[token for token in decoys if token not in target]
            if len(decoys)<2:
                continue
            choices=tuple(int(token) for token in rng.permutation(target+decoys[:2]))
            prefix=torch.tensor(encode("Passage: "+paragraph["context"]))
            def q(index,fmt):
                token=target[index]
                suffix=torch.tensor(encode(fmt.format(options[token]["question"])))
                return Query("natural",suffix,choices,choices.index(token),"natural")
            key="natural:"+str(count)
            if count>=skip:
                yield key,prefix,"rephrase",q(0,"\nQuestion: {}\nAnswer:"),q(0,"\nBased on the passage: {}\nAnswer:")
                yield key,prefix,"different-fact",q(0,"\nQuestion: {}\nAnswer:"),q(1,"\nQuestion: {}\nAnswer:")
            count+=1
            if count==limit+skip:return
    raise ValueError(f"only {count} eligible natural passages for {limit + skip} requested")


def evaluate(model,rows,device):
    out=[]
    cached_key=None
    rng=np.random.default_rng(72501)
    which=rng.choice(128,size=32,replace=False)
    for key,ids,kind,a,b in rows:
        if key!=cached_key:
            with torch.no_grad(): _,h=cached_forward(model,ids[None].to(device))
            cached_key=key
        ga,ca=gradient(model,a,h,device)
        gb,cb=gradient(model,b,h,device)
        for i,x,y in zip(LAYERS,ga,gb):
            record=pair(x,y)
            def erasure(q):
                opts=torch.tensor(q.choices,device=device)
                ids=q.tokens[None].to(device)
                with torch.no_grad():
                    scores,_=cached_forward(model,ids,clone(h),choices=opts)
                    dropped=clone(h)
                    dropped[i].state[...,which.tolist()]=0
                    shifted,_=cached_forward(model,ids,dropped,choices=opts)
                    return float(margin(shifted,q.gold)-margin(scores,q.gold))
            av,bv=erasure(a),erasure(b)
            state=h[i].state[0].flatten(0,1).detach().cpu().double()
            linear=[-float((vector[:,which]*state[:,which]).sum()) for vector in (x,y)]
            out.append({"family":key,"case":kind,"layer":i+1,"same_answer":a.gold==b.gold,
                        "lengths":[len(a.tokens),len(b.tokens)],"correct":[ca,cb],
                        "deletion":[abs(av),abs(bv)],"signed_deletion":[av,bv],"linear_deletion":linear,**record})
        print(key,kind,flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","squad","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="*",default=[])
    p.add_argument("--device",default="mps")
    p.add_argument("--families",type=int,default=4)
    p.add_argument("--natural-only",action="store_true")
    p.add_argument("--natural-families",type=int,default=8)
    p.add_argument("--natural-skip",type=int,default=0)
    a=p.parse_args()
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,a.device)
    model=ReferenceMamba(weights,count)
    if not a.natural_only:
        emit(a.output/"synthetic.json",evaluate(model,synthetic(tok,a.families),a.device))
    excluded={r["id"] for p in a.exclude for r in json.loads(p.read_text())["real_qa"]}
    emit(a.output/"natural.json",evaluate(model,natural(tok,a.squad,a.natural_families,excluded,skip=a.natural_skip),a.device))


if __name__=="__main__":
    main()
