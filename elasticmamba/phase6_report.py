"""Paired counterfactual statistics using a family as the sampling unit."""
import argparse
import json
from pathlib import Path

import numpy as np

from .phase5_evaluation import emit


def compact(doc):
    return {(x["family"],x["endpoint"]):x for x in doc["families"]}


def summarize(path):
    def read(key):return json.loads((path/f"{key}.json").read_text())
    names=["Full","Ghost112",*(f"{method}-{seed}" for seed in (63709,63809)
                            for method in ("ordinary","paired","contrast"))]
    data={name:read(name) for name in names}
    items={k:compact(v) for k,v in data.items()}
    rng=np.random.default_rng(63917)

    def estimate(a,alpha,upper=False,cap=None):
        x=np.asarray(a)
        mean=float(x.mean())
        if np.std(x)==0 and cap is not None:
            return mean,mean+(cap-mean)*(1-alpha**(1/len(x)))
        b=x[rng.integers(len(x),size=(30000,len(x)))].mean(1)
        return mean,float(np.quantile(b,1-alpha if upper else alpha))

    def acc(row):
        return (int(row["left"])+int(row["right"]))/2
    full=items["Full"]
    keys=sorted({k[0] for k in full})
    alpha=.05/14
    capability={}
    for domain in ("color","number","relationship"):
        for endpoint in ("near","far"):
            sk=[k for k in keys if k.startswith(domain+":")]
            capability[domain,endpoint]=estimate([acc(full[k,endpoint]) for k in sk],.05/6,cap=0)
    output={"family_n":len(keys),"models":{},"contrast_vs_paired":{}}
    for name in names:
        d=items[name]
        entries={}
        for endpoint in ("near","far","variant","negative"):
            q=[d[key,endpoint] for key in keys]
            entries[endpoint]={"accuracy":float(np.mean([acc(x) for x in q])),
                               "pair_accuracy":float(np.mean([x["pair_correct"] for x in q])),
                               "response":float(np.mean([x["response"] for x in q])),
                               "changes":float(np.mean([x["prediction_changes"] for x in q]))}
        main={}
        for domain in ("color","number","relationship"):
            for endpoint in ("near","far"):
                sk=[k for k in keys if k.startswith(domain+":")]
                f=[acc(full[k,endpoint]) for k in sk]
                values=[acc(d[k,endpoint])-ref for k,ref in zip(sk,f)]
                main[domain,endpoint]=(0.,0.) if name=="Full" else estimate(values,.05/(7*(len(names)-1)),cap=-1),capability[domain,endpoint]
        nl={v["id"]:v["nll"] for v in data[name]["language"]}
        f_nl={v["id"]:v["nll"] for v in data["Full"]["language"]}
        lang=estimate([nl[k]-f_nl[k] for k in f_nl],.05/(7*(len(names)-1)),upper=True)
        qa=data[name]["real_qa"]
        output["models"][name]={"endpoints":entries,"real_qa":{"n":len(qa),"correct":sum(x["correct"] for x in qa)},"six":{":".join(k):{"delta":v[0],"full_capability":v[1]}
                                                          for k,v in main.items()},"language_vs_full":lang,
                                  "quality_pass":None if name=="Full" else lang[1]<=.1 and all(v[0][1]>=-.05 and v[1][1]>.25 for v in main.values())}

    def box(a,b):
        data={}
        for name,fun in (("paired_correct",lambda row,target: int(row["pair_correct"])),
                         ("response",lambda row,target: row["response"]),
                         ("teacher_response_error",lambda row,target: abs(row["response"]-target["response"]))):
            byseed=[]
            for seed in (63709,63809):
                ma,mb=items[f"{a}-{seed}"],items[f"{b}-{seed}"]
                vals=[[fun(ma[k,e],full[k,e])-fun(mb[k,e],full[k,e]) for e in ("near","far")] for k in keys]
                byseed.append(np.mean(vals,axis=1))
            per_family=np.mean(byseed,axis=0)
            lower=estimate(per_family,alpha,cap=-1 if name=="paired_correct" else None)[1]
            upper=estimate(per_family,alpha,upper=True,cap=1 if name=="paired_correct" else None)[1]
            data[name]={"delta":float(per_family.mean()),"lower":lower,"upper":upper,
                        "per_seed":[float(x.mean()) for x in byseed]}
        per_seed=[]
        for seed in (63709,63809):
            la={r["id"]:r["nll"] for r in read(f"{a}-{seed}")["language"]}
            lb={r["id"]:r["nll"] for r in read(f"{b}-{seed}")["language"]}
            per_seed.append([la[k]-lb[k] for k in sorted(la)])
        data["language_delta"]=estimate(np.mean(per_seed,axis=0),alpha,upper=True)
        return data

    output["contrast_vs_paired"]=box("contrast","paired")
    output["paired_vs_ordinary"]=box("paired","ordinary")
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    emit(a.output,summarize(a.input))


if __name__=="__main__":
    main()
