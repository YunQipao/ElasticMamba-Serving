"""Family-level inference for query geometry, deletion magnitude, and sequence controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .phase5_evaluation import emit


def interval(values, alpha, rng):
    values=np.asarray(values,dtype=float)
    draws=values[rng.integers(len(values),size=(20000,len(values)))].mean(1)
    return {"n":len(values),"mean":float(values.mean()),
            "lower":float(np.quantile(draws,alpha)),"upper":float(np.quantile(draws,1-alpha))}


def geometry(rows,rng):
    family=defaultdict(list)
    for row in rows:
        d=row["against_target"]
        family[row["family"]].append([
            row["union_rank90"]-row["individual"]["target"]["rank90"],
            d["paraphrase"]["overlap8"]-d["same-domain"]["overlap8"],
            d["paraphrase"]["overlap8"]-(d["other-domain-1"]["overlap8"]+d["other-domain-2"]["overlap8"])/2,
        ])
    values=np.asarray([np.mean(group,axis=0) for group in family.values()])
    return {name:interval(values[:,i],.05/6,rng) for i,name in enumerate(
        ("union_rank90_minus_single","paraphrase_minus_other_fact","paraphrase_minus_other_domain"))}


def magnitude(cal,test):
    # Each calibration cohort is disjoint from the replication. The calibration
    # targets for the evaluation domain are excluded before fitting each scale.
    domains=sorted({r["domain"] for r in test})
    names=list(test[0]["predictions"])
    output={}
    for name in names:
        groups=defaultdict(list)
        for domain in domains:
            target=[r for r in test if r["domain"]==domain]
            for layer in sorted({r["layer"] for r in target}):
                sample=[r for r in cal if r["domain"]!=domain and r["layer"]==layer]
                x=np.asarray([r["predictions"][name] for r in sample]).ravel()
                y=np.abs(np.asarray([r["actual"] for r in sample]).ravel())
                scale=float(np.dot(x,y)/max(np.dot(x,x),1e-30))
                typical=max(float(y.mean()),1e-30)
                for row in target:
                    if row["layer"]!=layer:
                        continue
                    actual=np.abs(row["actual"])
                    err=np.abs(np.asarray(row["predictions"][name])*scale-actual).mean()
                    groups[(domain,row["family"])].append((err,err/typical))
        means={domain:np.asarray([np.mean(v,axis=0) for (d,_),v in groups.items() if d==domain]).mean(0)
               for domain in domains}
        table={d:{"mae_margin":float(m[0]),"mae_over_calibration_mean":float(m[1])} for d,m in means.items()}
        output[name]={"domains":table,"mean_mae_margin":float(np.mean([m[0] for m in means.values()])),
                      "worst_domain_mae_margin":float(max(m[0] for m in means.values()))}
    return output


def sequences(raw,rng):
    rows={model:{(r["family"],r["condition"]):r for r in entries} for model,entries in raw.items()}
    conditions=("correct-first","wrong-first","unrelated-answer","length-matched-neutral","empty-first","free-greedy-one-token")
    groups={}
    def score(data,f,c):
        return int(data[f,c]["correct"])
    families=sorted(f for f,c in rows["Full"] if c=="direct")
    n=len(conditions)*len(rows)+3
    for model,data in rows.items():
        result={}
        for condition in conditions:
            effect=[score(data,f,condition)-score(data,f,"direct") for f in families]
            if model!="Full":
                effect=[v-score(rows["Full"],f,condition)+score(rows["Full"],f,"direct")
                        for f,v in zip(families,effect)]
            result[condition]=interval(effect,.05/(2*n),rng)
        groups[model]=result
    groups["Full_correct_minus_matched_controls"]={
        name:interval([score(rows["Full"],f,"correct-first")-score(rows["Full"],f,name) for f in families],
                      .05/(2*n),rng)
        for name in ("wrong-first","unrelated-answer","length-matched-neutral")}
    chance=[score(rows["Full"],f,"direct") for f in families]
    groups["Full_direct_ability"]=interval(chance,.05,rng)
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","replication","sequence","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    rng=np.random.default_rng(64004)
    def read(path):
        return json.loads(path.read_text())
    ref=read(a.reference/"erasure.json")
    rep=read(a.replication/"erasure.json")
    emit(a.output,{"geometry":{"reference":geometry(read(a.reference/"geometry.json"),rng),
                               "replication":geometry(read(a.replication/"geometry.json"),rng)},
                   "heldout_magnitude":magnitude(ref,rep),
                   "sequential_interactions":sequences({
                       k:read(a.sequence/(k+".json")) for k in ("Full","Ghost112","Phase5Mixed","Phase5Future")
                   },rng)})


if __name__=="__main__":
    main()
