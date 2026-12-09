"""Offline answer-gradient subspace with a matched wrong-target control."""
import argparse
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_data import facts
from .phase5_evaluation import documents, emit, score
from .phase5_future import fitted, make_matrices, prefix
from .phase5_reference import ReferenceMamba, checkpoint


def gradient_readouts(model,bank,device):
    count=len(model.layers)
    rank=model.layers[0].rank
    estimates={name:[torch.zeros((rank,rank),dtype=torch.float64) for _ in range(count)]
               for name in ("goal","wrong-goal")}
    for row in bank:
        inputs=row.ids[None].to(device)
        position=torch.tensor([row.ends[0]],device=device)
        choices=torch.tensor([row.options],device=device)
        # The future suffix after the chosen read does not influence the measured margin.
        inputs=inputs[:,:row.ends[0]+1]
        variables={}
        traces={}
        def observe(i):
            def collect(trace):
                traces[i]=trace
                variable=torch.zeros_like(trace.u,requires_grad=True)
                variables[i]=variable
                return variable
            return collect
        logits=model(inputs,intervene={i:observe(i) for i in range(count)},positions=position,choices=choices)[0]
        for name,target in (("goal",row.targets[0]),("wrong-goal",(row.targets[0]+1)%len(row.options))):
            others=[x for x in range(len(row.options)) if x!=target]
            loss=logits[target]-logits[others].logsumexp(0)
            derivatives=torch.autograd.grad(loss,tuple(variables.values()),retain_graph=name=="goal")
            with torch.no_grad():
                for i,dy in enumerate(derivatives):
                    tr=traces[i]
                    attenuation=tr.log_a[0,row.cutoff:].cumsum(0).exp()
                    g=torch.einsum("thp,tn->hpn",dy[0,row.cutoff:]*attenuation[...,None],
                                   tr.c[0,row.cutoff:]).flatten(0,1).cpu().double()
                    estimates[name][i].addmm_(g.T,g)
        del logits, derivatives, loss, variables, traces
    return estimates


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","ghost","basis","books","plan","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--families",type=int,default=24)
    parser.add_argument("--device",default="mps")
    args=parser.parse_args()
    torch.set_num_threads(6)
    tok=Tokenizer.from_file(str(args.tokenizer))
    weights,count=checkpoint(args.model,args.device)
    model=ReferenceMamba(weights,count)
    docs,_=documents(tok,args.books,args.plan,"calibration")
    cal=[r for r in facts(tok,"calibration",8) if r.key.split(":")[1] in ("0","5")]
    started=time.perf_counter()
    estimate=gradient_readouts(model,cal,args.device)
    with torch.inference_mode():
        stats=make_matrices(model,docs,[],args.device)
    duration=time.perf_counter()-started
    docs,ledger=documents(tok,args.books,args.plan,"discovery")
    bank=list(facts(tok,"discovery",args.families,multi=True))
    emit(args.output/"calibration.json",{"families":len(cal)//2,"prompts":len(cal),
         "tokens":sum(len(r.ids) for r in cal),"backward_passes":2*len(cal),
         "calibration_seconds":duration,"discovery_docs":ledger})
    for name,obs in estimate.items():
        target=[.5*q+.5*r*q.trace()/r.trace().clamp_min(1e-30) for q,r in zip(stats["ordinary"],obs)]
        bases=prefix(fitted(stats["write"],target,args.device),96)
        row=score(model,docs,bank,args.device,bases=bases)
        emit(args.output/(name+"96.json"),row)
    emit(args.output/"runtime.json",{"elapsed_seconds":time.perf_counter()-started})


if __name__=="__main__":
    main()
