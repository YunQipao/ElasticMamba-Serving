"""Paired quality, format interactions, and fixed-rank compression statistics."""
import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .phase5_evaluation import emit


def read(path):
    return json.loads(path.read_text())


def boot(values,rng,alpha=.025):
    x = np.asarray(values,dtype=float)
    if not len(x):
        return None
    means = x[rng.integers(len(x),size=(12000,len(x)))].mean(1)
    lo,hi = np.quantile(means,[alpha,1-alpha])
    return {"n":len(x),"mean":float(x.mean()),"lower":float(lo),"upper":float(hi)}


def cluster(values, rng, alpha=.025):
    by = defaultdict(list)
    for key,val in values:
        by[key].append(val)
    return boot([np.mean(x) for x in by.values()],rng,alpha)


def group_metrics(a,b,rng,alpha):
    key = lambda r: (r.get("family",r.get("document_sha256")),r.get("condition"))
    lookup = {key(row):row for row in b}
    paired = [(row,lookup[key(row)]) for row in a]
    cluster_for = lambda r: r.get("cluster",key(r)[0])
    acc = None
    if a and "correct" in a[0]:
        acc = cluster([(cluster_for(x),int(x["correct"])-int(y["correct"])) for x,y in paired],rng,alpha)
    gain = cluster([(cluster_for(x),(x["nll"]-y["nll"])/(x["tokens"] if "document_sha256" in x else 1))
                    for x,y in paired],rng,alpha)
    out={"rows":len(a),"loss_change":gain}
    if acc:
        out.update({"correct":sum(x["correct"] for x in a),"ref_correct":sum(x["correct"] for x in b),
                    "accuracy_change":acc,
                    "reference_ability":cluster([(cluster_for(x),int(y["correct"])) for x,y in paired],rng,alpha)})
    return out


def compare(a,b,rng):
    result={}
    alpha=.05/(2*len(a))
    for role,left in a.items():
        if role not in b:
            continue
        right=b[role]
        result[role]={"all":group_metrics(left,right,rng,alpha)}
        if role in ("seen","unseen","natural-qa"):
            masks = sorted({row["condition"] for row in left})
            for mode in masks:
                data = [x for x in left if x["condition"] == mode]
                ref = [x for x in right if x["condition"] == mode]
                result[role][mode]=group_metrics(data,ref,rng,alpha/len(masks))
            for domain in sorted({x["domain"] for x in left}):
                for mode in masks:
                    data=[x for x in left if x["domain"]==domain and x["condition"]==mode]
                    ref=[x for x in right if x["domain"]==domain and x["condition"]==mode]
                    result[role][domain+":"+mode]=group_metrics(data,ref,rng,alpha/len(masks)/3)
    return result


def native(path,rng):
    results={p.name.removesuffix("-quality.json"):read(p)["scores"] for p in path.glob("*-quality.json")}
    if "full" not in results:
        raise ValueError(f"missing Full baseline in {path.name}")
    summary={"vs_full":{name:compare(value,results["full"],rng) for name,value in sorted(results.items())}}
    matches={}
    for name,value in sorted(results.items()):
        if name.startswith(("A-","B-","C-","D-")):
            recipe,rank,seed,extent,step = name.split("-")
            for control,key in (("adapted-full",f"{recipe}-128-{seed}-{extent}-{step}"),
                                ("ordinary",f"A-{rank}-{seed}-bc-{step}"),
                                ("fixed-mix",f"B-{rank}-{seed}-bc-{step}"),
                                ("scope-bc",f"{recipe}-{rank}-{seed}-bc-{step}"),
                                ("fixed-bass","bass")):
                if key in results and key != name:
                    matches[f"{name}:{control}"]=compare(value,results[key],rng)
    gates={}
    endpoints=[f"{domain}:{mode}" for domain in ("color","number","relationship") for mode in ("near","far")]
    for method, table in summary["vs_full"].items():
        memory=[table["unseen"][key] for key in endpoints]+[table["natural-qa"]["all"]]
        language=table["language"]["all"]["loss_change"]["upper"]
        memory_low=min(cell["accuracy_change"]["lower"] for cell in memory)
        lbd=table["lambada"]["all"]["accuracy_change"]["lower"]
        ability=min(cell["reference_ability"]["lower"] for cell in memory)
        gates[method] = {"language_upper":language,"memory_worst_lower":memory_low,
                         "lambada_lower":lbd,"full_ability_worst_lower":ability,
                         "quality_screen":language<=.1 and memory_low>=-.05 and lbd>=-.05 and ability>.25}
    repeats = defaultdict(list)
    for name in sorted(results):
        if not name.startswith("D-112-"):
            continue
        _, _, seed, extent, step = name.split("-")
        ordinary = name.replace("D-", "A-", 1)
        if extent == "bc" and ordinary in results:
            repeats[step].append((seed, name, ordinary))
    replicated = {}
    for step, arms in repeats.items():
        if len(arms) < 2:
            continue
        effects = defaultdict(list)
        for _, name, ordinary in arms:
            for role in ("seen", "unseen", "natural-qa", "lambada"):
                for method, reference in (("ordinary", ordinary), ("fixed-bass", "bass")):
                    if reference not in results:
                        continue
                    left, right = results[name][role], results[reference][role]
                    key = lambda row: (row.get("family", row.get("document_sha256")), row.get("condition"))
                    ref = {key(row): row for row in right}
                    for row in left:
                        family = row.get("cluster", key(row)[0])
                        effects[(role, method)].append((family, int(row["correct"]) - int(ref[key(row)]["correct"])))
        replicated[step] = {"seeds": [seed for seed, _, _ in arms],
                            "effects": {f"{role}:{method}": cluster(pairs, rng, .05 / (2 * 8))
                                        for (role, method), pairs in effects.items()}}
    return summary | {"matched":matches,"replicated":replicated,"general_quality_screen":gates}


def geometry(path,rng):
    def deletion_gap(row):
        return float(np.mean([abs(abs(a) - abs(b)) for a, b in row["drops"]]))

    output={}
    for corpus in ("synthetic","real"):
        p=path/f"{corpus}.json"
        if not p.exists():
            continue
        rows=read(p)
        stats={}
        contrasts=sorted({x["contrast"] for x in rows})
        styles=sorted({x["context"] for x in rows})
        for style in styles:
            stats[style]={}
            for far in sorted({x["far"] for x in rows}):
                for contrast in contrasts:
                    group=[x for x in rows if x["context"]==style and x["far"]==far and x["contrast"]==contrast]
                    if not group:
                        continue
                    name=("far" if far else "near")+":"+contrast
                    stats[style][name]={k:cluster([(x["cluster"],x[k]) for x in group],rng) for k in ("cosine","overlap2","overlap4")}
                    stats[style][name].update({
                        "families":len({x["family"] for x in group}),
                        "full_accuracy":cluster([(x["cluster"],float(np.mean(x["correct"]))) for x in group],rng),
                        "query_loss_gap":cluster([(x["cluster"],deletion_gap(x)) for x in group],rng),
                        "rank90_added":cluster([(x["cluster"],x["rank_joint"][1]-.5*(x["rank_a"][1]+x["rank_b"][1]))
                                                for x in group],rng),
                        "accuracy_after":cluster([(x["cluster"],float(np.mean(x["correct_after"]))) for x in group],rng),
                    })
        paired={ (x["family"],x["layer"],x["far"],x["context"],x["contrast"]):x for x in rows }
        for target in ("change_same","change_answer"):
            for scope in ("narrative","real"):
                for field in ("overlap2","overlap4","cosine","deletion_gap"):
                    delta=[]
                    value = deletion_gap if field == "deletion_gap" else lambda row: row[field]
                    for x in rows:
                        if (x["context"],x["contrast"])!=("table","paraphrase"):
                            continue
                        root=(x["family"],x["layer"],x["far"])
                        keys=[(*root,scope,k) for k in ("paraphrase",target)]+[(*root,"table",target)]
                        if all(k in paired for k in keys):
                            a,b,c=(paired[k] for k in keys)
                            delta.append((x["cluster"],value(a)-value(b)-value(x)+value(c)))
                    if delta:
                        comparisons = 4 if field == "deletion_gap" else 12
                        stats[f"{scope}-minus-table:{target}:{field}"] = cluster(delta,rng,.05/(2*comparisons))
        # Fit transport from overlap to the difference in absolute effects using
        # disjoint article/family clusters, and compare to a constant and to
        # direct first-order state/gradient predictions.
        x=[]; y=[]; linear=[]; held=[]
        for r in rows:
            for actual,approx in zip(r["drops"],r["linear"]):
                x.append([1.,r["overlap2"],r["overlap4"],abs(r["cosine"])])
                y.append(abs(abs(actual[0])-abs(actual[1])))
                linear.append(abs(abs(approx[0])-abs(approx[1])))
                held.append(int(r["cluster"][-1],16)%2==1)
        x,y,linear=np.array(x),np.array(y),np.array(linear)
        held=np.array(held)
        stats["prediction"] = {
            "calibration_clusters":len({r["cluster"] for r in rows if int(r["cluster"][-1],16)%2==0}),
            "test_clusters":len({r["cluster"] for r in rows if int(r["cluster"][-1],16)%2==1}),
            "gradient_state_mae":float(np.abs(y[held]-linear[held]).mean()) if held.any() else None,
        }
        if held.any() and (~held).any():
            coef=np.linalg.lstsq(x[~held],y[~held],rcond=None)[0]
            stats["prediction"].update({
                "constant_mae":float(np.abs(y[held]-y[~held].mean()).mean()),
                "geometry_mae":float(np.abs(y[held]-x[held]@coef).mean())})
        output[corpus]=stats
    return output


def query(path,rng):
    rows=read(path)
    out={"families":len(rows),"full_correct":sum(r["full"] for r in rows),"methods":{}}
    for name in rows[0]["methods"]:
        y=[r["methods"][name] for r in rows]
        comparisons={}
        for control in ("fixed-BASS","fixed-GHOST"):
            d=[int(a["correct"])-int(r["methods"][control]["correct"]) for a,r in zip(y,rows)]
            sd=float(np.std(d,ddof=1))
            n=ceil(((NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.8))*sd/.02)**2) if sd>0 else None
            comparisons[control]={"paired":boot(d,rng,.05/(2*8)),"paired_sd":sd,
                                  "approx_families_for_2pp_80pct":n}
        out["methods"][name]={"correct":sum(a["correct"] for a in y),
           "preserved":sum(r["full"] and a["correct"] for r,a in zip(rows,y)),
           "new_wrong":sum(r["full"] and not a["correct"] for r,a in zip(rows,y)),
           "corrected":sum(not r["full"] and a["correct"] for r,a in zip(rows,y)),
           "versus_fixed":comparisons,
           **{k:float(np.median([a[k] for a in y])) for k in
              ("selection_s","mapping_s","replay_s","extra_probe_s","basis_bytes","cache_bytes")}}
    q=[r["query_first"] for r in rows if "query_first" in r]
    out["query_first"]={"families":len(q),"full":sum(r["full"] for r in q),"bass":sum(r["bass"] for r in q)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    rng=np.random.default_rng(83893)
    result={}
    for model in ("130","370"):
        for fn,sub in ((native,"native"),(geometry,"geometry")):
            location=a.root/sub/model
            if location.is_dir():
                result[f"{sub}{model}"]=fn(location,rng)
    for model in ("130","370"):
        p=a.root/"external"/model
        if (p/"capability.json").is_file():
            result[f"quac{model}"]={"capability":read(p/"capability.json")}
            if (p/"transfer-ability.json").is_file():
                result[f"quac{model}"]["transfer_ability"]=read(p/"transfer-ability.json")
                result[f"quac{model}"]["geometry"]=geometry(p,rng)
        transfer = a.root / "transfer" / f"{model}.json"
        if transfer.is_file():
            result[f"native_transfer{model}"] = {
                key: value for key, value in read(transfer).items() if key != "scores"
            }
        control = a.root / "control" / f"{model}.json"
        if control.is_file():
            result[f"context_control{model}"] = {
                key: value for key, value in read(control).items() if key != "scores"
            }
        wrapper = a.root / "wrapper" / model / "synthetic.json"
        if wrapper.is_file():
            result[f"wrapper{model}"] = geometry(wrapper.parent, rng)
    q=a.root/"query/scores.json"
    if q.is_file():
        result["query370"]=query(q,rng)
    emit(a.output,result)


if __name__=="__main__":
    main()
