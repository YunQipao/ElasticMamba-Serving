"""Query-conditioned gradient geometry and leakage-free deletion prediction."""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase5_report import rank
from .phase6_cache import cached_forward, clone
from .phase6_data import DOMAINS, bank

LAYERS=(5,11,17)


def margin(scores,value):
    others=[x for x in range(scores.size(-1)) if x!=value]
    return scores[...,value]-scores[...,others].logsumexp(-1)


def geometry(g):
    d=g[0].flatten(0,1).detach().cpu().double()
    magnitude=float(d.norm())
    d=d/max(magnitude,1e-30)
    cov=d.T@d
    values,basis=torch.linalg.eigh(cov)
    return d,cov,values.clamp_min(0),basis[:,-8:],magnitude


def spectrum90(cov):
    values=torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    return int((values.cumsum(0)<.9*values.sum()).sum())+1


def compare_geometry(a,b):
    x,_,_,qa,_=a
    y,_,_,qb,_=b
    singular=torch.linalg.svdvals(qa.T@qb).clamp(0,1)
    return {"cosine":float((x*y).sum()),"overlap8":float(singular.square().mean()),
            "mean_angle_deg":float(singular.acos().mean()*180/math.pi)}


def gradient(model,query,cache,device):
    initial=clone(cache)
    params={i:initial[i].state.requires_grad_() for i in LAYERS}
    reads={}
    ids=query.tokens.to(device)[None]
    choices=torch.tensor(query.choices,device=device)
    logits,_=cached_forward(model,ids,initial,choices=choices,states=params,capture_read=reads)
    guessed=int(logits.detach()[0].argmax())
    oracle=torch.autograd.grad(margin(logits,query.gold).sum(),tuple(params.values()),retain_graph=True)
    guessed_grad=torch.autograd.grad(margin(logits,guessed).sum(),tuple(params.values()))
    last={i:reads[i][0,-min(4,reads[i].size(1)):].detach().cpu().double() for i in LAYERS}
    return logits.detach(),dict(zip(LAYERS,oracle)),dict(zip(LAYERS,guessed_grad)),last


def masked_rows(state,masks):
    d=state[0].flatten(0,1).detach().cpu().double()
    return d[None]*masks.cpu()[:,None]


def evidence(rows,cov):
    return torch.einsum("bpn,nm,bpm->b",rows,cov,rows).tolist()


def covariance(v):
    v=v.flatten(0,-2).detach().cpu().double()
    return (v.T@v)/max(float(v.square().sum()),1e-30)


def evaluate(model,cal,test,bass,spectra,ghost,device):
    pool=defaultdict(list)
    with torch.no_grad():
        for c in cal:
            _,hist=cached_forward(model,c.prefix[None].to(device))
            # These reads and target gradients are only used in offline, disjoint calibration.
            with torch.enable_grad():
                _,grads,_,read=gradient(model,c.query,hist,device)
            for i in LAYERS:
                pool[(c.query.field,i)].append((geometry(grads[i])[1],covariance(read[i])))
    rng=np.random.default_rng(63991)
    fixed={}
    for i in LAYERS:
        random=rng.random((8,4,32)).argsort(-1)[...,:8]
        mask=np.zeros((8,4,32),np.float32)
        np.put_along_axis(mask,random,1,axis=-1)
        fixed[i]=torch.from_numpy(mask.reshape(8,128)).to(device)

    result=[]
    geometry_rows=[]
    gate=[]
    other_families=defaultdict(list)
    for c in test:
        reads={}
        prefix=c.prefix[None].to(device)
        with torch.no_grad():
            _,hist=cached_forward(model,prefix,capture_read=reads)
            prefix_read={i:covariance(reads[i][:,-4:]) for i in LAYERS}
        by={i:{} for i in LAYERS}
        queries=[("target",c.query),("paraphrase",c.paraphrase),
                 *zip(("same-domain","other-domain-1","other-domain-2","far"),c.alternatives)]
        for label,q in queries:
            logits,truth,guessed,_=gradient(model,q,hist,device)
            ref=float(margin(logits,q.gold)[0])
            if label=="target":
                with torch.no_grad():
                    whole=torch.cat((prefix,q.tokens[None].to(device)),1)
                    probs=model(whole,positions=torch.tensor([whole.size(1)-1],device=device),
                                choices=torch.tensor([q.choices],device=device))
                    restarted,_=cached_forward(model,q.tokens[None].to(device),clone(hist),
                                               choices=torch.tensor(q.choices,device=device))
                    err=float((logits-probs).abs().max())
                    rel=float((logits-probs).norm()/probs.norm().clamp_min(1e-10))
                    if not torch.allclose(logits,probs,atol=.002,rtol=.0002) or rel>2e-5:
                        raise RuntimeError(f"reference cache gate failed: {err}/{rel}")
                    gate.append({"family":c.key,"max_abs":err,"relative_l2":rel,
                                 "cloned_branch_max_abs":float((logits-restarted).abs().max())})
            for i in LAYERS:
                by[i][label]=geometry(truth[i])
                if label not in ("target","same-domain","other-domain-1","other-domain-2","far"):
                    continue
                mask=fixed[i]
                t=masked_rows(hist[i].state,mask)
                with torch.no_grad():
                    shifted=clone(hist,8)
                    shifted[i].state.mul_(1-mask[:,None,None,:])
                    altered,_=cached_forward(model,q.tokens[None].to(device).expand(8,-1),shifted,
                                             choices=torch.tensor(q.choices,device=device))
                    change=(margin(altered,q.gold)-ref).cpu().tolist()
                source=[x for k in DOMAINS if k!=q.field for x in pool[k,i]]
                joint=sum(x[0] for x in source)/len(source)
                readout=sum(x[1] for x in source)/len(source)
                gv=ghost[i]
                bq=bass[i].cpu().double()
                spectrum=spectra[i].cpu().double().clamp_min(0)
                bass_metric=(bq*spectrum)@bq.T
                predictions={
                    "state-energy":t.square().sum((1,2)).tolist(),
                    "prefix-instantaneous":evidence(t,prefix_read[i]),
                    "GHOST":evidence(t,torch.diag(gv)),
                    "BASS-spectrum":evidence(t,bass_metric),
                    "heldout-query-tail":evidence(t,readout),
                    "heldout-union":evidence(t,joint),
                    "prefix-union":evidence(t,.5*joint+.5*prefix_read[i]),
                    "known-query-guess":(t*guessed[i][0].flatten(0,1).cpu().double()).sum((1,2)).abs().tolist(),
                    "oracle":(t*truth[i][0].flatten(0,1).cpu().double()).sum((1,2)).abs().tolist(),
                }
                result.append({"family":c.key,"query":label,"domain":q.field,"layer":i+1,"far":q.far,
                              "baseline_correct":int(logits[0].argmax())==q.gold,
                              "actual":change,"predictions":predictions})
        for i,views in by.items():
            points={label:{"norm":v[-1],"rank90":spectrum90(v[1])} for label,v in views.items()}
            union=sum(views[label][1] for label in ("target","same-domain","other-domain-1","other-domain-2"))
            rows={label:compare_geometry(views["target"],v) for label,v in views.items() if label!="target"}
            prior=other_families[(c.query.field,i)]
            same_template=None
            if prior:
                basis=views["target"][3]
                same_template=float(torch.linalg.svdvals(basis.T@prior[-1]).square().mean())
            prior.append(views["target"][3])
            geometry_rows.append({"family":c.key,"layer":i+1,"individual":points,
                                  "prior_same_template_overlap8":same_template,
                                  "union_rank90":spectrum90(union),"against_target":rows})
        print("family",c.key,flush=True)
        if device=="mps":
            torch.mps.empty_cache()
    return result,geometry_rows,gate


def summarize(rows,geometry_rows):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        truth=rank(np.abs(row["actual"]))
        for name,v in row["predictions"].items():
            predicted=rank(v)
            if truth.std()==0 or predicted.std()==0:
                continue
            rho=float(np.corrcoef(truth,predicted)[0,1])
            error=float(np.abs(truth-predicted).mean()/7)
            groups["all",name][row["family"]].append((rho,error))
            groups[row["domain"],name][row["family"]].append((rho,error))
    method={}
    for (domain,name),group in groups.items():
        values={k:np.mean(v,axis=0).tolist() for k,v in group.items()}
        method.setdefault(domain,{})[name]={
            "families":len(values),"spearman":float(np.mean([v[0] for v in values.values()])),
            "rank_error":float(np.mean([v[1] for v in values.values()])),"family_values":values}
    controls=("state-energy","prefix-instantaneous","GHOST","BASS-spectrum","heldout-query-tail","heldout-union")
    rng=np.random.default_rng(63993)
    comparisons={}
    for name in controls:
        a,b=method["all"]["prefix-union"],method["all"][name]
        keys=sorted(a["family_values"].keys()&b["family_values"].keys())
        delta=np.array([a["family_values"][k][0]-b["family_values"][k][0] for k in keys])
        boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
        comparisons[name]={"mean":float(delta.mean()),"lower":float(np.quantile(boot,.05/len(controls)))}
    geometry={}
    for layer in LAYERS:
        subset=[x for x in geometry_rows if x["layer"]==layer+1]
        group={"families":len(subset),"target_rank90":float(np.mean([x["individual"]["target"]["rank90"] for x in subset])),
               "union_rank90":float(np.mean([x["union_rank90"] for x in subset]))}
        cross=[x["prior_same_template_overlap8"] for x in subset if x["prior_same_template_overlap8"] is not None]
        group["same_template_different_family_overlap8"]=float(np.mean(cross)) if cross else None
        for label in subset[0]["against_target"]:
            group[label]={k:float(np.mean([x["against_target"][label][k] for x in subset]))
                          for k in ("cosine","overlap8","mean_angle_deg")}
        geometry[str(layer+1)]=group
    return {"prediction":method,"prefix_union_comparisons":comparisons,"geometry":geometry,
            "interventions":sum(map(lambda x:len(x["actual"]),rows))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","ghost","basis","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="mps")
    p.add_argument("--families",type=int,default=4)
    p.add_argument("--test-role",choices=("confirmation","replication"),default="confirmation")
    a=p.parse_args()
    tok=Tokenizer.from_file(str(a.tokenizer))
    torch.set_num_threads(4)
    weights,count=checkpoint(a.model,a.device)
    model=ReferenceMamba(weights,count)
    old=torch.load(a.basis,map_location="cpu",weights_only=True)
    source=json.loads(a.ghost.read_text())["112"]
    # Use inherited continuous coordinate scores rather than the selected top-112 mask.
    ghost=[torch.as_tensor(x,dtype=torch.float64) for x in source["scores"]]
    if any(v.shape!=(128,) for v in ghost):
        raise ValueError("GHOST input must contain each original state score per layer")
    cal=list(bank(tok,"calibration",a.families))
    test=list(bank(tok,a.test_role,a.families,mixed=True))
    started=time.perf_counter()
    rows,geometry,gates=evaluate(model,cal,test,old["q_dt"],old["singular_values_dt"],ghost,a.device)
    emit(a.output/"erasure.json",rows)
    emit(a.output/"geometry.json",geometry)
    emit(a.output/"gates.json",gates)
    report=summarize(rows,geometry)
    report.update(calibration_families=len(cal),test_families=len(test),test_role=a.test_role,seconds=time.perf_counter()-started)
    emit(a.output/"summary.json",report)


if __name__=="__main__":
    main()
