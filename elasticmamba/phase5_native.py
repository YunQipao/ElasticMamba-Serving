"""Matched native B/C teacher and query-loss experiments on the FP32 reference."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from .phase5_data import facts
from .phase5_evaluation import documents, emit, score
from .phase5_reference import ReferenceMamba, checkpoint
from .pilot_data import book_tokens

RECIPES = ("ce","bass","full","dual","mixed","future","full-adapt","lora")


def coordinates(path, rank):
    document=json.loads(path.read_text())
    levels=sorted((int(k),v["coordinates"]) for k,v in document.items())
    orders=[]
    for i in range(len(levels[0][1])):
        ordered,seen=[],set()
        for size,rows in levels:
            if size>rank: break
            current=set(rows[i])
            if len(current)!=size or not seen.issubset(current):
                raise ValueError("GHOST coordinates must be nested")
            ordered.extend(sorted(current-seen))
            seen=current
        if len(ordered)!=rank:
            raise ValueError(f"missing GHOST rank {rank}")
        orders.append(ordered)
    return orders


def train(recipe, student, teacher, bases, corpus, memory, device, steps):
    teacher_bases=[q[:, :112] for q in bases]
    torch.manual_seed(52163)
    for layer in student.layers:
        if recipe=="lora":
            layer.adapt_lora()
        else:
            layer.adapt_bc()
    params=list(student.parameters())
    opt=torch.optim.AdamW(params,lr=1e-4)
    rng=np.random.default_rng(52017)
    data=list(corpus.values())
    picks=[(book,k) for book,seq in enumerate(data) for k in range(0,len(seq)-129,128)]
    teacher_time=0.0
    counts={"language":0,"memory":0,"queries":0}
    started=time.perf_counter()
    curve=[]
    def sync():
        if device=="mps":
            torch.mps.synchronize()
    for step in range(steps):
        use_memory=recipe in ("mixed","future") and step%4==3
        positions=None
        if use_memory:
            samples=[memory[k] for k in rng.integers(len(memory),size=4)]
            seq=[]
            for r in samples:
                answer=r.options[r.targets[-1]]
                seq.append(torch.cat((r.ids,torch.tensor([answer]))))
            batch=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True)
            batch=F.pad(batch,(0,(-(batch.size(1)-1))%64)).to(device)
            lengths=torch.tensor([len(r) for r in seq],device=device)
            mask=torch.arange(batch.size(1)-1,device=device)[None]<lengths[:,None]-1
            qmask=torch.zeros_like(mask)
            for j,r in enumerate(samples):
                qmask[j,list(r.ends)]=True
            positions=qmask
            counts["queries"]+=int(qmask.sum())
            counts["memory"]+=sum(len(r)-1 for r in seq)
        else:
            rows=[picks[k] for k in rng.integers(len(picks),size=4)]
            batch=torch.as_tensor(np.stack([data[i][start:start+129] for i,start in rows]),device=device)
            mask=torch.ones_like(batch[:,:-1],dtype=torch.bool)
            counts["language"]+=512
        inputs,labels=batch[:,:-1],batch[:,1:]
        sync()
        started_teacher=time.perf_counter()
        targets=[]
        with torch.no_grad():
            if recipe in ("full","dual","mixed","future","full-adapt"):
                targets.append(teacher(inputs).log_softmax(-1))
            if recipe in ("bass","dual"):
                targets.append(teacher(inputs,bases=teacher_bases).log_softmax(-1))
        if targets:
            sync()
            teacher_time+=time.perf_counter()-started_teacher
        prediction=student(inputs)
        ce=F.cross_entropy(prediction.transpose(1,2),labels,reduction="none")
        observed=mask.sum()
        def average(values):
            return (values*mask).sum()/observed
        if positions is not None:
            # Identical labels, masks and teacher forecasts for the paired mixed recipes.
            ce=average(ce)*.75+(ce*positions).sum()/positions.sum()*.25
        else:
            ce=average(ce)
        if not targets:
            loss=ce
        else:
            log_probs=prediction.log_softmax(-1)
            kl=sum(F.kl_div(log_probs,t,reduction="none",log_target=True).sum(-1)
                   for t in targets)/len(targets)
            if recipe=="future" and positions is not None:
                kl=average(kl)*.5+(kl*positions).sum()/positions.sum()*.5
            else:
                kl=average(kl)
            loss=.75*ce+.25*kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        value=float(loss.detach()) if (step+1)%16==0 or step==0 or step+1==steps else None
        if device=="mps" and (step+1)%8==0:
            del prediction, targets, ce, loss
            if "log_probs" in locals():
                del log_probs, kl
            torch.mps.empty_cache()
        if (step+1)%16==0 or step==0 or step+1==steps:
            curve.append({"step":step+1,**counts,"loss":value,"norm":float(norm)})
            print(recipe,curve[-1],flush=True)
    sync()
    return {"steps":steps,**counts,"total_seconds":time.perf_counter()-started,
            "teacher_seconds":teacher_time,"active_parameter_bytes":sum(p.nbytes for p in params),"curve":curve}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","ghost","basis","books","plan","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=64)
    parser.add_argument("--families",type=int,default=32)
    parser.add_argument("--device",default="mps")
    parser.add_argument("--recipes",nargs="+",choices=RECIPES,default=RECIPES)
    parser.add_argument("--phase4-262",type=Path)
    parser.add_argument("--phase4-million",type=Path)
    a=parser.parse_args()
    torch.set_num_threads(6)
    device=a.device
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,device)
    full=ReferenceMamba(weights,count)
    rank112=coordinates(a.ghost,112)
    basis=[q.to(device) for q in torch.load(a.basis,weights_only=True,map_location="cpu")["q_dt"]]
    corpus,_=book_tokens(a.books,tok,"train")
    train_memory=list(facts(tok,"train",160,multi=True,offsets=("near","far")))
    docs, ledger=documents(tok,a.books,a.plan,"discovery")
    eval_memory=list(facts(tok,"discovery",a.families,multi=True))
    emit(a.output/"documents.json",ledger)
    emit(a.output/"Full.json",score(full,docs,eval_memory,device))
    emit(a.output/"Ghost112.json",score(ReferenceMamba(weights,count,rank112),docs,eval_memory,device))
    emit(a.output/"BASS112.json",score(full,docs,eval_memory,device,bases=[q[:,:112] for q in basis]))
    for name,source in (("Phase4-262",a.phase4_262),("Phase4-million",a.phase4_million)):
        if source:
            previous=torch.load(source,weights_only=True,map_location="cpu")
            model=ReferenceMamba({k:v.to(device) for k,v in previous.items()},count)
            emit(a.output/(name+".json"),score(model,docs,eval_memory,device))
            del previous,model
    for recipe in a.recipes:
        student=ReferenceMamba(weights,count,None if recipe=="full-adapt" else rank112)
        run=train(recipe,student,full,basis,corpus,train_memory,device,a.steps)
        emit(a.output/(recipe+"-training.json"),run)
        temporary=a.output/(recipe+".part")
        torch.save({k:v.detach().cpu() for k,v in student.named_parameters()},temporary)
        temporary.replace(a.output/(recipe+".pt"))
        if recipe!="lora":
            for layer in student.layers:
                layer.merge_bc()
        result=score(student,docs,eval_memory,device)
        label="teacher-full" if recipe=="full" else recipe
        emit(a.output/(label+".json"),result)
        del student


if __name__=="__main__":
    main()
