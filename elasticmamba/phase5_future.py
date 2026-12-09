"""Frozen-trajectory state observability, controlled erasure, and same-rank subspaces."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase4_data import new_documents
from .phase5_data import facts
from .phase5_evaluation import documents, emit, score
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba, checkpoint

METHODS=("ordinary","tail","propagated","time-shuffle","matched","fact-shuffle","random-readout")


def outer_rows(v):
    return v.T @ v


def make_matrices(model,docs,bank,device):
    size=model.layers[0].rank
    def empty():
        return [torch.zeros((size,size),dtype=torch.float64) for _ in model.layers]
    observed={name:empty() for name in ("write",*METHODS)}
    def language(i):
        def add(tr):
            b=tr.b[0].detach().cpu().double()
            c=tr.c[0].detach().cpu().double()
            decay=model.layers[i].a.exp().detach().cpu()
            dt=(-tr.log_a[0].detach().cpu()/decay).mean(1).double()
            observed["write"][i]+=outer_rows(b*dt[:,None])/len(b)
            observed["ordinary"][i]+=outer_rows(c)/len(c)
        return add
    for _, ids in docs:
        model(ids[None].to(device), observed={i:language(i) for i in range(len(model.layers))},
              positions=torch.tensor([len(ids)-1],device=device),choices=torch.zeros((1,1),device=device,dtype=torch.long))

    def query(i,row):
        def add(tr):
            read=tr.c[0].detach().cpu().double()
            write=tr.b[0].detach().cpu().double()
            log_a=torch.cat((torch.zeros(1,tr.log_a.size(-1)),tr.log_a[0].detach().cpu())).double().cumsum(0)
            for end,source in zip(row.ends,row.writes):
                ticks=torch.arange(max(row.cutoff,end-3),end+1)
                c=read[ticks]
                tail=outer_rows(c)/len(c)
                factor=(2*(log_a[ticks+1]-log_a[row.cutoff])).exp().mean(1)
                foil=row.cutoff+(end-ticks)
                shifted=(2*(log_a[foil+1]-log_a[row.cutoff])).exp().mean(1)
                actual=(log_a[ticks+1]-log_a[source+1]).exp().mean(1)
                foil_source=(source+row.cutoff//2)%row.cutoff
                wrong=(log_a[ticks+1]-log_a[foil_source+1]).exp().mean(1)
                signal=(c*write[max(0,source-3):source+1].mean(0)).sum(-1).square()
                wrong_signal=(c*write[max(0,foil_source-3):foil_source+1].mean(0)).sum(-1).square()
                observed["tail"][i]+=tail
                # Prespecified pseudo-query offsets inside the fact region, same read count.
                phase=int(row.key.split(":")[1])+source
                distractors=(ticks*19 + phase*11) % row.cutoff
                observed["random-readout"][i]+=outer_rows(read[distractors])/len(c)
                for key,w in (("propagated",factor),("time-shuffle",shifted),
                              ("matched",actual.square()*signal),("fact-shuffle",wrong.square()*wrong_signal)):
                    observed[key][i]+=outer_rows(c*w.sqrt()[:,None])/len(c)
        return add
    for row in bank:
        model(row.ids[None].to(device),observed={i:query(i,row) for i in range(len(model.layers))},
              positions=torch.tensor([row.ends[-1]],device=device),choices=torch.zeros((1,1),device=device,dtype=torch.long))
    for key in METHODS[1:]:
        observed[key]=[.5*q+.5*r*q.trace()/r.trace().clamp_min(1e-30)
                       for q,r in zip(observed["ordinary"],observed[key])]
    return observed


def fitted(write,read,device,group=32):
    mats=[]
    for p,q in zip(write,read):
        blocks=[]
        for start in range(0,len(p),group):
            part=slice(start,start+group)
            vals,vecs=torch.linalg.eigh(p[part,part])
            root=(vecs*vals.clamp_min(1e-9).sqrt())@vecs.T
            effect=root@q[part,part]@root
            _,directions=torch.linalg.eigh(effect)
            blocks.append(torch.linalg.qr(root@directions.flip(-1)).Q.float())
        mats.append(torch.stack(blocks).to(device))
    return mats


def prefix(matrices,rank):
    return [torch.block_diag(*(q[..., :rank//len(q)].unbind(0))) for q in matrices]


def state_at(tr,cutoff):
    la=tr.log_a[:,:cutoff].cumsum(1)
    factors=(la[:,-1:]-la).exp()
    return torch.einsum("bthp,btn->bhpn",tr.x[:,:cutoff]*factors[...,None],tr.b[:,:cutoff])


def erasure(tr,cutoff,mask):
    state=state_at(tr,cutoff)*mask[:,None,None,:]
    attenuation=tr.log_a[:,cutoff:].cumsum(1).exp()
    removed=-torch.einsum("bhpn,btn->bthp",state,tr.c[:,cutoff:])*attenuation[...,None]
    return torch.cat((torch.zeros_like(tr.u[:,:cutoff]),removed),1)


def intervene(model,rows,mat,bass,spectrum,device):
    rng=np.random.default_rng(52041)
    results=[]
    for row in rows:
        args=torch.tensor([row.ends[0]],device=device)
        choices=torch.tensor([row.options],device=device)
        target=row.targets[0]
        other=[i for i in range(len(row.options)) if i!=target]
        def margin(scores):
            return scores[:,target]-scores[:,other].logsumexp(1)
        inputs=row.ids[None].to(device)
        for layer in (5,11,17):
            traces={}
            with torch.no_grad():
                clean=margin(model(inputs,observed={layer:lambda tr:traces.update(trace=tr)},
                                   positions=args,choices=choices))[0]
            trace=traces["trace"]
            order=rng.random((8,4,32)).argsort(axis=-1)
            erase=np.zeros((8,4,32),dtype=np.float32)
            np.put_along_axis(erase,order[...,:8],1,axis=-1)
            masks=torch.from_numpy(erase.reshape(8,-1)).to(device)
            state=state_at(trace,row.cutoff)[0].detach().cpu().double()
            tensor=(state[None]*masks.cpu()[:,None,None,:]).flatten(1,2)
            scores={name:torch.einsum("bpn,nm,bpm->b",tensor,mat[name][layer],tensor).tolist()
                    for name in METHODS}
            scores["energy"]=tensor.square().sum((1,2)).tolist()
            gs=bass[layer].cpu().double()
            eig=spectrum[layer].cpu().double().clamp_min(0)
            scores["bass-spectrum"]=((tensor@gs).square()*eig).sum((1,2)).tolist()
            with torch.no_grad():
                def removal(tr): return erasure(tr,row.cutoff,masks)
                true=margin(model(inputs.expand(8,-1),intervene={layer:removal},
                                  positions=args.expand(8),choices=choices.expand(8,-1)))
                null=margin(model(inputs,intervene={layer:lambda tr:erasure(tr,row.cutoff,masks[:1]*0)},
                                  positions=args,choices=choices))[0]
                repeated=type(trace)(*(x.expand(8,*x.shape[1:]) for x in vars(trace).values()))
                delta=erasure(repeated,row.cutoff,masks)
                scores["local-trajectory-exact"]=delta.square().sum((1,2,3)).tolist()
            variable=torch.zeros_like(trace.u,requires_grad=True)
            first=margin(model(inputs,intervene={layer:lambda _:variable},positions=args,choices=choices))
            grad=torch.autograd.grad(first.sum(),variable)[0]
            scores["answer-linearization"]=(delta*grad).sum((1,2,3)).abs().tolist()
            results.append({"id":row.key,"layer":layer,"cutoff":row.cutoff,"null_error":float((null-clean).abs()),
                            "signed_margin_change":(true-clean).tolist(),"predictors":scores})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","ghost","basis","books","plan","protection","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--device",default="mps")
    parser.add_argument("--families",type=int,default=32)
    parser.add_argument("--interventions",action="store_true")
    parser.add_argument("--interventions-only",action="store_true")
    parser.add_argument("--language-control-only",action="store_true")
    parser.add_argument("--role",choices=("discovery","confirmation"),default="discovery")
    parser.add_argument("--select",nargs="+",default=METHODS)
    args=parser.parse_args()
    torch.set_num_threads(6)
    time0=time.perf_counter()
    device=args.device
    tok=Tokenizer.from_file(str(args.tokenizer))
    weights,count=checkpoint(args.model,device)
    full=ReferenceMamba(weights,count)
    bundle=torch.load(args.basis,weights_only=True,map_location="cpu")
    bass=[q.to(device) for q in bundle["q_dt"]]
    cal,cal_info=documents(tok,args.books,args.plan,"calibration")
    bank=list(facts(tok,"calibration",8,multi=True))
    with torch.inference_mode():
        if args.language_control_only:
            book_ids=json.loads(args.plan.read_text())["calibration"]
            extra=[]
            for i,row in enumerate(bank):
                windows,_=new_documents(tok,args.books,[book_ids[i%len(book_ids)]],52101+i,length=len(row.ids))
                extra.extend(windows)
            matrices=make_matrices(full,cal+extra,[],device)
        else:
            matrices=make_matrices(full,cal,bank,device)
    args.output.mkdir(parents=True,exist_ok=True)
    emit(args.output/"calibration.json",{"documents":cal_info,"prompts":len(bank),
         "query_count":sum(len(r.ends) for r in bank),"query_tokens":sum(len(r.ids) for r in bank),
         "seconds":time.perf_counter()-time0,"language_only_control":args.language_control_only})
    docs,ledger=documents(tok,args.books,args.plan,args.role)
    examples=list(facts(tok,args.role,args.families,multi=True))
    emit(args.output/"documents.json",ledger)
    if args.interventions_only:
        sub=[r for r in examples if r.key.split(":")[1] in ("0","9")]
        emit(args.output/"interventions.json",intervene(full,sub,matrices,bass,bundle["singular_values_dt"],device))
        emit(args.output/"runtime.json",{"elapsed_seconds":time.perf_counter()-time0})
        return
    if args.language_control_only:
        bases=fitted(matrices["write"],matrices["ordinary"],device)
        for rank in (96,112):
            emit(args.output/f"ordinary-extra{rank}.json",
                 score(full,docs,examples,device,bases=prefix(bases,rank)))
        emit(args.output/"runtime.json",{"elapsed_seconds":time.perf_counter()-time0,
             "matched_added_language_tokens":sum(len(r.ids) for r in bank)})
        return
    emit(args.output/"Full.json",score(full,docs,examples,device))
    ranks=json.loads(args.protection.read_text())["SPAR112"]
    assert sum(ranks)==112*count
    protected=[torch.eye(q.size(0),device=device) if rank==q.size(0) else q[:,:rank]
               for q,rank in zip(bass,ranks)]
    emit(args.output/"SPAR112.json",score(full,docs,examples,device,bases=protected))
    rng=torch.Generator().manual_seed(52062)
    random_orders=[torch.randperm(128,generator=rng).tolist() for _ in range(count)]
    for rank in (96,112):
        ghost=ReferenceMamba(weights,count,coordinates(args.ghost,rank))
        emit(args.output/f"GHOST{rank}.json",score(ghost,docs,examples,device))
        emit(args.output/f"BASS{rank}.json",score(full,docs,examples,device,bases=[q[:,:rank] for q in bass]))
        del ghost
        random_state=ReferenceMamba(weights,count,[o[:rank] for o in random_orders])
        emit(args.output/f"Random{rank}.json",score(random_state,docs,examples,device))
        del random_state
        for name in args.select:
            method=fitted(matrices["write"],matrices[name],device)
            row=score(full,docs,examples,device,bases=prefix(method,rank))
            emit(args.output/f"{name}{rank}.json",row)
            print(name,rank,flush=True)
    if args.interventions:
        sub=[r for r in examples if r.key.split(":")[1] in ("0","9")]
        emit(args.output/"interventions.json",intervene(full,sub,matrices,bass,bundle["singular_values_dt"],device))
    emit(args.output/"runtime.json",{"elapsed_seconds":time.perf_counter()-time0})


if __name__=="__main__":
    main()
