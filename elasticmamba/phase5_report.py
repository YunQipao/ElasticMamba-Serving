"""Explicit paired endpoint and intervention summaries without access to corpus text."""
import argparse
import json
from pathlib import Path

import numpy as np

from .phase4_stats import pair
from .phase5_evaluation import emit


def rank(values):
    values=np.asarray(values)
    order=np.argsort(values,kind="stable")
    out=np.empty(len(order))
    start=0
    while start<len(order):
        stop=start+1
        while stop<len(order) and values[order[start]]==values[order[stop]]:
            stop+=1
        out[order[start:stop]]=(start+stop-1)/2
        start=stop
    return out


def predictor_summary(rows):
    values={}
    for row in rows:
        target=rank(np.abs(row["signed_margin_change"]))
        for name, raw in row["predictors"].items():
            guess=rank(raw)
            if guess.std()==0 or target.std()==0:
                continue
            rho=float(np.corrcoef(target,guess)[0,1])
            err=float(np.mean(np.abs(target-guess))/(len(guess)-1))
            by=values.setdefault(name,{})
            domain,_,distance=row["id"].split(":")
            for key in ("all",domain,distance):
                by.setdefault(key,[]).append((rho,err))
    return {name:{group:{"groups":len(v),"mean_spearman":float(np.mean(v,axis=0)[0]),
                         "median_spearman":float(np.median(v,axis=0)[0]),
                         "mean_rank_error":float(np.mean(v,axis=0)[1])}
                  for group,v in by.items()} for name,by in values.items()}


def subsets(result):
    data={}
    for task in ("memory","second_query","real_qa","lambada"):
        values=result.get(task,[])
        if not values:
            continue
        buckets={"all":values}
        if task in ("memory","second_query"):
            for key in ("color","number","relationship"):
                buckets[key]=[v for v in values if v["id"].startswith(key+":")]
            for count in (6,12):
                buckets[f"facts-{count}"]=[v for v in values if v["facts"]==count]
            for distance in ("near","far"):
                buckets[distance]=[v for v in values if v["id"].endswith(":"+distance)]
            for order in (0,1):
                buckets[f"query-order-{order}"]=[
                    v for v in values if (int(v["id"].split(":")[1])//8)%2==order]
        data[task]={k:{"n":len(v),"correct":sum(x["correct"] for x in v),
                       "mean_nll":sum(x["nll"] for x in v)/len(v)}
                    for k,v in buckets.items() if v}
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--confirm",action="store_true")
    p.add_argument("--direct",nargs="*",default=[])
    a=p.parse_args()
    read=lambda file:json.loads(file.read_text())
    names={}
    for f in sorted(a.input.glob("*.json")):
        r=read(f)
        if isinstance(r,dict) and isinstance(r.get("language"),list) and isinstance(r.get("memory"),list):
            names[f.stem]=r
    summary={"quality":{},"task_subsets":{},"direct":{}}
    if names and "Full" in names:
        ref=names["Full"]
        alpha=.05/(7*max(len(names)-1,1)) if a.confirm else None
        for name,r in names.items():
            summary["quality"][name]=pair(ref,r,alpha if name!="Full" else None)
            summary["task_subsets"][name]=subsets(r)
    for direct in a.direct:
        candidate,reference=direct.split(":")
        alpha=.05/(7*len(a.direct)) if a.confirm else None
        d=pair(names[reference],names[candidate],alpha)
        summary["direct"][direct]=d
    if (a.input/"interventions.json").exists():
        rows=read(a.input/"interventions.json")
        summary["intervention"]={"groups":len(rows),"max_erasure_null_error":max(x["null_error"] for x in rows),
                                 "predictors":predictor_summary(rows)}
    emit(a.output,summary)


if __name__=="__main__":
    main()
