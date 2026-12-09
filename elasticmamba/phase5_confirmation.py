"""Read-only joint evaluation of explicitly selected checkpoints and compression bases."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from .phase5_data import capability_facts, facts
from .phase5_evaluation import documents, emit, score
from .phase5_future import fitted, make_matrices, prefix
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba, checkpoint


def squad_cases(tok,path,limit):
    root=json.loads(path.read_text())
    tokenize=lambda x:tok.encode(x,add_special_tokens=False).ids
    rng=np.random.default_rng(52083)
    table=[]
    for article in root["data"]:
        for paragraph in article["paragraphs"]:
            items=[]
            text=paragraph["context"]
            for qa in paragraph["qas"]:
                labels={x["text"].strip() for x in qa["answers"]}
                if len(labels)!=1:
                    continue
                label=next(iter(labels))
                only=tokenize(" "+label)
                if len(only)==1 and re.fullmatch(r"[A-Za-z0-9]+",label):
                    items.append((qa,only[0]))
            options=sorted({a for _,a in items})
            if len(options)<4:
                continue
            for qa,gold in items:
                other=[x for x in options if x!=gold]
                choices=[gold,*rng.choice(other,3,replace=False).tolist()]
                rng.shuffle(choices)
                ids=tokenize(f"Passage: {text}\nQuestion: {qa['question']}\nAnswer:")
                if len(ids)<=384:
                    table.append((qa["id"],torch.tensor(ids),choices,choices.index(gold)))
    rng.shuffle(table)
    return table[:limit]


@torch.inference_mode()
def qa_score(model, rows, device, bases=None):
    result=[]
    ordered=sorted(rows,key=lambda r:len(r[1]))
    for start in range(0,len(ordered),8):
        group=ordered[start:start+8]
        inputs=torch.nn.utils.rnn.pad_sequence([r[1] for r in group],batch_first=True).to(device)
        choices=torch.tensor([r[2] for r in group],device=device)
        positions=torch.tensor([len(r[1])-1 for r in group],device=device)
        target=torch.tensor([r[3] for r in group],device=device)
        logits=model(inputs,bases=bases,positions=positions,choices=choices)
        losses=F.cross_entropy(logits,target,reduction="none").tolist()
        result.extend({"id":r[0],"correct":r[3]==label,"nll":loss}
                      for r,label,loss in zip(group,logits.argmax(1).tolist(),losses))
    return result


def lambada_cases(tok,arrow,exclusions,limit=128):
    import pyarrow as pa
    hidden=set()
    for path in exclusions:
        text=path.read_text()
        rows=[json.loads(line) for line in text.splitlines()] if path.suffix==".jsonl" else json.loads(text)
        for row in rows:
            digest=row.get("document_sha256",row.get("sha256"))
            if digest:
                hidden.add(digest)
    with pa.memory_map(str(arrow),"r") as source:
        texts=pa.ipc.open_stream(source).read_all()["text"].to_pylist()
    encode=lambda t: tok.encode(t,add_special_tokens=False).ids
    rng=np.random.default_rng(52089)
    chosen=[]
    for i in rng.permutation(len(texts)):
        text=texts[i].strip()
        digest=hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if digest in hidden or " " not in text:
            continue
        start,last=text.rsplit(" ",1)
        start_ids,last_ids=encode(start),encode(" "+last)
        if not start_ids or not last_ids or len(start_ids)+len(last_ids)>384:
            continue
        if encode(text)!=start_ids+last_ids:
            continue
        chosen.append((int(i),digest,start_ids,last_ids))
        hidden.add(digest)
        if len(chosen)==limit:
            return chosen
    raise ValueError("LAMBADA exclusion set leaves insufficient examples")


@torch.inference_mode()
def lambada_score(model,rows,device,bases=None):
    result=[]
    ordered=sorted(rows,key=lambda r:len(r[2])+len(r[3]))
    for offset in range(0,len(ordered),8):
        group=ordered[offset:offset+8]
        ids=[torch.tensor(pfx+answer[:-1]) for _,_,pfx,answer in group]
        pad=torch.nn.utils.rnn.pad_sequence(ids,batch_first=True)
        pad=F.pad(pad,(0,(-pad.size(1))%64)).to(device)
        sites=torch.zeros((len(group),max(len(r[3]) for r in group)),dtype=torch.long)
        for i,(_,_,start,answer) in enumerate(group):
            sites[i,:len(answer)]=torch.arange(len(start)-1,len(start)+len(answer)-1)
        logits=model(pad,bases=bases,positions=sites.to(device))
        for i,(idx,digest,_,answer) in enumerate(group):
            label=torch.tensor(answer,device=device)
            pred=logits[i,:len(answer)]
            result.append({"index":idx,"document_sha256":digest,"tokens":len(answer),
                           "correct":bool(torch.equal(pred.argmax(-1),label)),
                           "nll":float(F.cross_entropy(pred,label,reduction="sum"))})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","ghost","basis","books","plan","squad","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--lambada",type=Path)
    p.add_argument("--exclude",type=Path,nargs="*",default=[])
    p.add_argument("--device",default="mps")
    p.add_argument("--families",type=int,default=256)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--ability-control",action="store_true")
    p.add_argument("--native",nargs="*",default=[])
    p.add_argument("--subspace",nargs="*",default=[])
    a=p.parse_args()
    torch.set_num_threads(6)
    device=a.device
    tok=Tokenizer.from_file(str(a.tokenizer))
    weights,count=checkpoint(a.model,device)
    full=ReferenceMamba(weights,count)
    docs,ledger=documents(tok,a.books,a.plan,"confirmation")
    bank=list(capability_facts(tok,a.families) if a.ability_control else facts(tok,"confirmation",a.families,multi=True))
    qcases=[] if a.ability_control else squad_cases(tok,a.squad,96)
    cases=lambada_cases(tok,a.lambada,a.exclude) if a.lambada else []
    emit(a.output/"metadata.json",{"documents":ledger,"families":a.families,"ability_control":a.ability_control,"real_qa":len(qcases),"lambada":len(cases),
         "real_qa_sha256":hashlib.sha256(a.squad.read_bytes()).hexdigest(),
         "contextual_qa_scope":"single-token candidates drawn from other answers in the same paragraph"})
    def evaluate(name,model,bases=None):
        row=score(model,docs,bank,device,bases=bases,batch=a.batch)
        row["real_qa"]=qa_score(model,qcases,device,bases)
        row["lambada"]=lambada_score(model,cases,device,bases)
        emit(a.output/(name+".json"),row)
        print(name,flush=True)
    evaluate("Full",full)
    if a.native:
        order=coordinates(a.ghost,112)
        evaluate("Ghost112",ReferenceMamba(weights,count,order))
        for entry in a.native:
            name,path=entry.split("=",1)
            state=torch.load(path,weights_only=True,map_location="cpu")
            if "backbone.embedding.weight" in state:
                model=ReferenceMamba({k:v.to(device) for k,v in state.items()},count)
            else:
                model=ReferenceMamba(weights,count,order)
                for layer in model.layers:
                    if any(key.endswith("w_in_a") for key in state):
                        layer.adapt_lora()
                    else:
                        layer.adapt_bc()
                error=model.load_state_dict(state,strict=False)
                if error.unexpected_keys or any("adapted" in k for k in error.missing_keys):
                    raise ValueError(error)
            evaluate(name,model)
            del model,state
    if a.subspace:
        cal,_=documents(tok,a.books,a.plan,"calibration")
        with torch.inference_mode():
            matrices=make_matrices(full,cal,list(facts(tok,"calibration",8,multi=True)),device)
        bass=torch.load(a.basis,weights_only=True,map_location="cpu")["q_dt"]
        for item in a.subspace:
            kind,rank=item.split(":")
            rank=int(rank)
            if kind=="BASS":
                basis=[q[:,:rank].to(device) for q in bass]
            elif kind=="GHOST":
                evaluate(kind+str(rank),ReferenceMamba(weights,count,coordinates(a.ghost,rank)))
                continue
            else:
                basis=prefix(fitted(matrices["write"],matrices[kind],device),rank)
            evaluate(kind+str(rank),full,basis)

if __name__=="__main__":
    main()
