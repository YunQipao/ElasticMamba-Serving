"""Semantically paired context format experiments and real cache deletions."""
import argparse
from dataclasses import replace
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_cache import Cache, cached_forward, clone
from .phase8_data import encode, natural, synthetic


LAYERS = (5,11,17)


def left_padded(seq, pad, device):
    n = max(map(len,seq))
    return torch.tensor([(pad,)*(n-len(x))+tuple(x) for x in seq],device=device)


def basis(gram):
    eig, vec = torch.linalg.eigh(gram)
    probability = eig.flip(0).clamp_min(0)
    probability = probability/probability.sum().clamp_min(1e-30)
    effective = float((-probability*probability.clamp_min(1e-30).log()).sum().exp())
    ranks = [int((probability.cumsum(0)<v).sum())+1 for v in (.8,.9,.95)]
    return vec.flip(1)[:,:4], ranks, effective


def measures(a,b,ga,gb,ea,eb):
    ua,ra,er_a = ea
    ub,rb,er_b = eb
    cross = ua.T@ub
    values = {f"overlap{k}":float(cross[:k,:k].square().sum()/k) for k in (2,4)}
    values["angles"] = (torch.linalg.svdvals(cross).clamp(0,1).acos()*180/torch.pi).tolist()
    norms = (float(ga.trace().clamp_min(1e-30)),float(gb.trace().clamp_min(1e-30)))
    values["cosine"] = float((a*b).sum()/max((norms[0]*norms[1])**.5,1e-15))
    _,joint,entropy = basis(ga/norms[0]+gb/norms[1])
    return values | {"rank_a":ra,"rank_b":rb,"rank_joint":joint,
                     "effective_a":er_a,"effective_b":er_b,"effective_joint":entropy}


def probe(model, history, suffix, choices, gold, anchor):
    init = clone(history,len(suffix))
    states = {i:init[i].state.requires_grad_() for i in LAYERS}
    logits,_ = cached_forward(model,suffix,init,choices=choices,states=states)
    row = torch.arange(len(suffix),device=suffix.device)
    margin = logits[row,gold] - logits[:,anchor]
    grad = torch.autograd.grad(margin.sum(),tuple(states.values()))
    return logits.detach(), [v.flatten(1,2).detach().cpu().double() for v in grad]


@torch.inference_mode()
def erase(model, history, suffix, choices, layer, masks):
    n = len(suffix)
    initial = clone(history,n*len(masks))
    for k,mask in enumerate(masks):
        initial[layer].state[n*k:n*(k+1),...,mask] = 0
    z,_ = cached_forward(model,suffix.repeat(len(masks),1),initial,choices=choices)
    return z.reshape(len(masks),n,-1)


def family_rows(model, tok, family, device, styles, masks, distances):
    pad = encode(tok,"\n")[0]
    prefix = left_padded([family.contexts[k] for k in styles],pad,device)
    with torch.no_grad():
        _,states = cached_forward(model,prefix)
    choices = torch.tensor(family.choices,device=device)
    anchor = next(i for i in range(len(family.choices)) if i not in family.golds)
    labels = (family.golds[0],family.golds[1],family.golds[2],family.golds[0])
    gold = torch.tensor(labels,device=device)
    out = []
    for j,style in enumerate(styles):
        original = [Cache(t.conv[j:j+1],t.state[j:j+1]) for t in states]
        for far in distances:
            filler = encode(tok," The staff set aside those files before turning back to this matter. "*4) if far else ()
            suffix = left_padded([filler+tuple(q) for q in family.queries[:4]],pad,device)
            logits, grads = probe(model,original,suffix,choices,gold,anchor)
            margin = (logits.gather(1,gold[:,None]).flatten()-logits[:,anchor]).cpu()
            before = logits.argmax(-1).cpu().tolist()
            for layer,g in zip(LAYERS,grads):
                altered = erase(model,original,suffix,choices,layer,masks)
                margin_after = altered.gather(2,gold[None,:,None].expand(len(masks),-1,1)).squeeze(-1)-altered[:,:,anchor]
                drop = (margin[None] - margin_after.cpu()).tolist()
                state = original[layer].state[0].flatten(0,1).cpu().double()
                linear = [((g[...,mask]*state[:,mask]).sum((1,2))).tolist() for mask in masks]
                energy = [float(state[:,mask].square().sum()/state.square().sum().clamp_min(1e-30)) for mask in masks]
                grams = g.mT @ g
                eigs = [basis(x) for x in grams]
                for name,k in (("paraphrase",3),("change_same",1),("change_answer",2)):
                    if name == "change_same" and family.domain == "natural" and (
                            "distinct_same_answer" not in family.contexts):
                        continue
                    out.append({"family":family.key,"cluster":family.cluster,"domain":family.domain,
                       "context":style,"far":far,"contrast":name,"layer":layer+1,
                       "prefix_tokens":len(prefix[0]),"suffix_tokens":len(suffix[0]),
                       "correct":[before[0]==labels[0],before[k]==labels[k]],
                       "drops":[[v[0],v[k]] for v in drop],
                       "linear":[[v[0],v[k]] for v in linear],"energy":energy,
                       "correct_after":[[bool(v[0]==labels[0]),bool(v[k]==labels[k])]
                                        for v in altered.argmax(-1).tolist()],
                       **measures(g[0],g[k],grams[0],grams[k],eigs[0],eigs[k])})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","train","dev","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--history",type=Path,nargs="+",required=True)
    p.add_argument("--synthetic",type=int,default=128)
    p.add_argument("--natural",type=int,default=36)
    p.add_argument("--device",default="mps")
    p.add_argument("--near-only",action="store_true")
    p.add_argument("--common-wrapper",action="store_true",
                   help="use the exact natural question wrapper on the synthetic questions")
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(a.tokenizer))
    constructed = list(synthetic(tok,"geometry",a.synthetic))
    if a.common_wrapper:
        before,after = "\nQuestion: ","\nAnswer:"
        rewritten = []
        for row in constructed:
            base = tok.decode(row.queries[0],skip_special_tokens=False)
            if not base.startswith(before) or not base.endswith(after):
                raise ValueError("unexpected question wrapper")
            question = base[len(before):-len(after)]
            alternate = encode(tok,f"\nUsing the text, answer this: {question}\nAnswer:")
            q = (*row.queries[:3],alternate,*row.queries[4:])
            rewritten.append(replace(row,queries=q))
        constructed = rewritten
    corpora = [("synthetic",constructed,("table","narrative"))]
    if a.natural:
        corpora.append(("real",natural(tok,a.train,a.dev,a.history,"geometry",a.natural),
                        ("table","narrative","real")))
    weights,count = checkpoint(a.model,a.device)
    model = ReferenceMamba(weights,count)
    rng = np.random.default_rng(83663)
    masks = [rng.choice(128,size=32,replace=False).tolist() for _ in range(2)]
    for key,families,styles in corpora:
        t = time.perf_counter()
        rows = []
        for i,family in enumerate(families):
            if i%12 == 0:
                print(key,i,flush=True)
            rows.extend(family_rows(model,tok,family,a.device,styles,masks,
                                    (False,) if a.near_only else (False,True)))
            if (i+1)%16 == 0 or i+1==len(families):
                emit(a.output/f"{key}.json",rows)
        emit(a.output/f"{key}-metadata.json",{"families":len(families),
            "article_clusters":len({f.cluster for f in families}),"wall_s":time.perf_counter()-t,
            "layers":[i+1 for i in LAYERS],"erased":32,"mask_seed":83663})


if __name__=="__main__":
    main()
