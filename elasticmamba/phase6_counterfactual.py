"""Native state retraining, with identical input batches for the two paired objectives."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase4_data import new_documents
from .phase5_confirmation import qa_score, squad_cases
from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba,checkpoint
from .pilot_data import book_tokens
from .phase6_data import bank


def indexed(ids, vocab, device):
    maximum=max(len(x) for x in ids)
    padded=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
    padded=F.pad(padded,(0,(-maximum)%32)).to(device)
    return padded,torch.tensor([len(x)-1 for x in ids],device=device),torch.tensor(vocab,device=device)


def differences(logits, targets):
    rows=torch.arange(0,len(logits),2,device=logits.device)
    a,b=targets[rows],targets[rows+1]
    return (logits[rows,a]-logits[rows,b])-(logits[rows+1,a]-logits[rows+1,b])


def fit(model,teacher,recipe,corpus,cases,seed,steps,device):
    for layer in model.layers:
        layer.adapt_bc()
    params=list(model.parameters())
    optim=torch.optim.AdamW(params,lr=1e-4)
    rng=np.random.default_rng(seed)
    seqs=list(corpus.values())
    locations=[(i,k) for i,seq in enumerate(seqs) for k in range(0,len(seq)-129,128)]
    timings={"lm_tokens":0,"valid_context_tokens":0,"answer_tokens":0,"pairs":0,"teacher_forward_calls":0,
             "teacher_seconds":0.0,"params_bytes":sum(p.nbytes for p in params),"curve":[]}
    started=time.perf_counter()
    def sync():
        if device=="mps":
            torch.mps.synchronize()
    for step in range(steps):
        memory=step%4==3
        locations_batch=rng.integers(len(locations),size=4)
        selected=rng.integers(len(cases),size=4)
        with_negative=step%8==7
        if memory:
            ids, opts, targets=[],[],[]
            for j,i in enumerate(selected[:2] if recipe!="ordinary" else selected):
                c=cases[i]
                q=c.alternatives[-1] if (step+j)%3==0 and not with_negative else c.query
                if with_negative:
                    q=c.unchanged_query
                histories=[c.prefix] if recipe=="ordinary" else [c.prefix,c.altered]
                for k,history in enumerate(histories):
                    ids.append(torch.cat((history,q.tokens)))
                    opts.append(q.choices)
                    targets.append(c.flipped if k and not with_negative else q.gold)
            pack,sites,options=indexed(ids,opts,device)
            labels=torch.tensor(targets,device=device)
            forward=lambda m:m(pack,positions=sites,choices=options)
            timings["valid_context_tokens"]+=sum(map(len,ids))
            timings["answer_tokens"]+=len(ids)
            if recipe!="ordinary": timings["pairs"]+=len(ids)//2
        else:
            row=[locations[k] for k in locations_batch]
            batch=torch.as_tensor(np.stack([seqs[i][p:p+129] for i,p in row]),device=device)
            labels=batch[:,1:]
            forward=lambda m:m(batch[:,:-1])
            timings["lm_tokens"]+=labels.numel()
        sync()
        t0=time.perf_counter()
        with torch.no_grad():
            t=forward(teacher)
        sync()
        timings["teacher_seconds"]+=time.perf_counter()-t0
        timings["teacher_forward_calls"]+=1
        s=forward(model)
        ce=F.cross_entropy(s.reshape(-1,s.size(-1)),labels.reshape(-1))
        kl=F.kl_div(s.log_softmax(-1),t.log_softmax(-1),reduction="none",log_target=True).sum(-1).mean()
        loss=.75*ce+.25*kl
        if memory and recipe=="contrast":
            a,b=labels[::2],labels[1::2]
            # Unrelated query pairs should preserve the whole centered choice vector.
            if with_negative:
                ds,dt=s[::2]-s[1::2],t[::2]-t[1::2]
                cf=F.smooth_l1_loss(ds-ds.mean(-1,keepdim=True),dt-dt.mean(-1,keepdim=True))
            else:
                cf=F.smooth_l1_loss(differences(s,labels),differences(t,labels))
            loss=loss+.1*cf
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
        if (step+1)%16==0 or step+1==steps:
            row={"step":step+1,"loss":float(loss.detach()),"grad_norm":float(norm)}
            timings["curve"].append(row)
            print(recipe,seed,row,flush=True)
        del s,t,loss,ce,kl
        if device=="mps" and (step+1)%8==0:
            torch.mps.empty_cache()
    sync()
    timings["wall_seconds"]=time.perf_counter()-started
    return timings


@torch.inference_mode()
def evaluate(model,cases,docs,device,qa=()):
    rows=[]
    for start in range(0,len(cases),8):
        examples=[]
        for c in cases[start:start+8]:
            for q,kind in ((c.query,"near"),(c.alternatives[-1],"far"),
                           (c.paraphrase,"variant"),(c.unchanged_query,"negative")):
                examples.extend((c.key,kind,q,h,q.gold if i==0 or kind=="negative" else c.flipped)
                                for i,h in enumerate((c.prefix,c.altered)))
        ids,ends,opts=indexed([torch.cat((h,q.tokens)) for _,_,q,h,_ in examples],
                             [q.choices for _,_,q,_,_ in examples],device)
        logits=model(ids,positions=ends,choices=opts).cpu()
        for i in range(0,len(examples),2):
            key,kind,q,_,a=examples[i]
            b=examples[i+1][-1]
            scores=logits[i:i+2]
            response=float((scores[0,a]-scores[0,b])-(scores[1,a]-scores[1,b]))
            if kind=="negative":
                centered=scores-scores.mean(1,keepdim=True)
                response=float((centered[0]-centered[1]).abs().mean())
            tops=scores.argmax(1).tolist()
            rows.append({"family":key,"endpoint":kind,"left":tops[0]==a,"right":tops[1]==b,
                         "pair_correct":tops==[a,b],"prediction_changes":tops[0]!=tops[1],"response":response})
    language=[]
    for start in range(0,len(docs),4):
        sample=docs[start:start+4]
        ids=torch.stack([x for _,x in sample]).to(device)
        ce=F.cross_entropy(model(ids)[:,:-1].transpose(1,2),ids[:,1:],reduction="none")
        language.extend({"id":k,"nll":v} for (k,_),v in zip(sample,ce.mean(1).tolist()))
    return {"families":rows,"language":language,"real_qa":qa_score(model,qa,device) if qa else []}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","ghost","books","plan","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--squad",type=Path)
    p.add_argument("--exclude-qa",type=Path)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--device",default="mps")
    p.add_argument("--seeds",type=int,nargs="+",default=(63709,63809))
    args=p.parse_args()
    import json
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(args.tokenizer))
    weights,count=checkpoint(args.model,args.device)
    full=ReferenceMamba(weights,count)
    order=coordinates(args.ghost,112)
    args.output.mkdir(parents=True,exist_ok=True)
    docs,ledger=new_documents(tok,args.books,json.loads(args.plan.read_text())["confirmation"],63983,length=128)
    corpus,hashes=book_tokens(args.books,tok,"train")
    cases=list(bank(tok,"train",96))
    discovery=list(bank(tok,"discovery",12))
    heldout=list(bank(tok,"confirmation",32))
    qa=[]
    if args.squad:
        excluded=set()
        if args.exclude_qa:
            excluded={v["id"] for v in json.loads(args.exclude_qa.read_text())["real_qa"]}
        qa=[row for row in squad_cases(tok,args.squad,480) if row[0] not in excluded][:48]
    emit(args.output/"metadata.json",{"books":ledger,"training_book_sha256":hashes,
         "training_families":len(cases),"confirm_families":len(heldout),"steps":args.steps,
         "seeds":args.seeds,"qa":len(qa)})
    emit(args.output/"Full.json",evaluate(full,heldout,docs,args.device,qa))
    emit(args.output/"Ghost112.json",evaluate(ReferenceMamba(weights,count,order),heldout,docs,args.device,qa))
    for seed in args.seeds:
        for recipe in ("ordinary","paired","contrast"):
            student=ReferenceMamba(weights,count,order)
            costs=fit(student,full,recipe,corpus,cases,seed,args.steps,args.device)
            key=f"{recipe}-{seed}"
            emit(args.output/f"{key}-training.json",costs)
            torch.save({k:v.detach().cpu() for k,v in student.named_parameters()},args.output/f"{key}.pt")
            for layer in student.layers:
                layer.merge_bc()
            emit(args.output/f"{key}.json",evaluate(student,heldout,docs,args.device,qa))
            emit(args.output/f"{key}-discovery.json",evaluate(student,discovery,[],args.device))
            del student
            if args.device=="mps":
                torch.mps.empty_cache()


if __name__=="__main__":
    main()
