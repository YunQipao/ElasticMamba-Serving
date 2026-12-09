"""Independent family-level statistics for Phase 7 quality and geometry."""
import argparse
import json
from math import ceil
from statistics import NormalDist
from pathlib import Path
from collections import defaultdict

import numpy as np

from .phase5_evaluation import emit
from .phase6_analysis import interval


def read(p):
    return json.loads(p.read_text())


def paired(values, alpha, rng, *, plan=False):
    values = np.asarray(values, dtype=float)
    result = interval(values, alpha, rng)
    if result["lower"] == result["upper"] and len(values):
        bound = 1 - alpha ** (1 / len(values))
        result["lower"] -= bound * (1 + result["mean"])
        result["upper"] += bound * (1 - result["mean"])
    if plan and len(values) > 1 and len(set(values)) > 1:
        std = float(values.std(ddof=1))
        z = NormalDist()
        result["paired_sd"] = std
        result["families_for_2pp_at_80pct_power"] = ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(.8)) * std / .02) ** 2)
    return result


def query(rows,rng):
    methods=list(rows[0]["candidates"])
    result={}
    for k in methods:
        values={}
        for field,ss in (("all",rows),("near",[x for x in rows if not x["far"]]),
                         ("far",[x for x in rows if x["far"]]),
                         ("full-wrong",[x for x in rows if not x["full_correct"]]),
                         ("full-correct",[x for x in rows if x["full_correct"]]),
                         *((d,[x for x in rows if x["family"].startswith(d+":")]) for d in ("color","number","relationship"))):
            groups=defaultdict(list)
            for x in ss:
                groups[x["family"]].append(int(x["candidates"][k]["correct"])-int(x["full_correct"]))
            full=sum(x["full_correct"] for x in ss)
            got=sum(x["candidates"][k]["correct"] for x in ss)
            values[field]={"n":len(ss),"correct":got,"full":full,
                           "paired_vs_full":paired([np.mean(v) for v in groups.values()],.05/(2*len(methods)),rng)}
        out={**values}
        for field in ("basis_s","map_s","replay_s","elapsed_s","visible_probe_s","cache_bytes","basis_bytes"):
            cells=[r["candidates"][k][field] for r in rows if field in r["candidates"][k]]
            if cells: out[field]=float(np.median(cells))
        result[k]=out
    direct={}
    comparisons=[(f"{method}-boundary-{n}",f"{ctrl}-boundary-{n}")
                 for n in (96,112) for method in ("grad","joint-coord","joint-basis","oracle")
                 for ctrl in ("tail","GHOST","BASS","visible-energy") if f"{ctrl}-boundary-{n}" in methods]
    for a,b in comparisons:
        grouped=defaultdict(list)
        for x in rows:
            grouped[x["family"]].append(int(x["candidates"][a]["correct"])-int(x["candidates"][b]["correct"]))
        direct[f"{a}:{b}"]=paired([np.mean(v) for v in grouped.values()],.05/(2*len(comparisons)),rng,plan=True)
    return {"models":result,"direct":direct,"full_correct":sum(x["full_correct"] for x in rows),
            "full_prefill_median_s":float(np.median([r["prefill_s"] for r in rows])),
            "query_forward_and_predicted_backward_median_s":float(np.median([r["probe_s"] for r in rows]))}


def native(folder,rng,language=None):
    output={}
    for role in ("discovery","confirm"):
        files=sorted(folder.glob("*-"+role+".json"))
        if not files:continue
        data={f.stem.removesuffix("-"+role):read(f) for f in files}
        if role == "confirm" and language:
            for name in data:
                data[name]["language"] = read(language / (name + ".json"))["language"]
        full=data["Full"]
        rows={}
        def endpoints(record):
            return {(x["family"],x["endpoint"]):(int(x["left"])+int(x["right"]))/2 for x in record["families"]}
        fd=endpoints(full)
        lang={r["id"]:r["nll"] for r in full["language"]}
        alpha=.05/(7*max(len(files)-1,1))
        for name,d in data.items():
            value=endpoints(d)
            groups={}
            for domain in ("color","number","relationship"):
                for end in ("near","far"):
                    sk=[key for key in fd if key[0].startswith(domain+":") and key[1]==end]
                    method = interval if name == "Full" else paired
                    effect=method([value[key]-fd[key] for key in sk],alpha,rng)
                    competence=interval([fd[key] for key in sk],.05/6,rng)
                    groups[domain+":"+end]={"effect":effect,"full":competence}
            quality=interval([r["nll"]-lang[r["id"]] for r in d["language"]],alpha,rng)
            rows[name]={"six":groups,"language":quality,
                        "quality_pass":name!="Full" and quality["upper"]<=.10 and all(
                            r["effect"]["lower"]>=-.05 and r["full"]["lower"]>.25 for r in groups.values())}
            rows[name]["mean_memory_delta"]=float(np.mean([v["effect"]["mean"] for v in groups.values()]))
            rows[name]["worst_memory_lower"]=min(v["effect"]["lower"] for v in groups.values())
        def compare(left, right, alpha):
            aa,bb=endpoints(left),endpoints(right)
            family=defaultdict(list)
            for key in aa:
                if key[1] in ("near","far"):
                    family[key[0]].append(aa[key]-bb[key])
            return paired([np.mean(v) for v in family.values()],alpha,rng,plan=True)

        direct={}
        vs_adapted={}
        for name,d in data.items():
            if not name.startswith(("direct-","progressive-")):
                continue
            step=name.rsplit("-",1)[1]
            if name.startswith("progressive-") and "direct-"+step in data:
                direct[name]=compare(d,data["direct-"+step],.025)
            if "full-adapt-"+step in data:
                vs_adapted[name]=compare(d,data["full-adapt-"+step],.0125)
        output[role]={"models":rows,"progressive_vs_direct":direct,"vs_same_budget_adapted_full":vs_adapted}
    return output


def geometry(folder,rng):
    out={}
    for model in ("130","370"):
        cells={}
        overlap_by_role={}
        for role in ("synthetic","natural","natural-heldout"):
            data=folder/model/(role+".json")
            if role == "natural-heldout" and not data.is_file():
                continue
            rows=read(data)
            groups=defaultdict(list)
            for r in rows:groups[r["case"]].append(r)
            cells[role]={}
            for name,items in groups.items():
                cells[role][name]={k:float(np.mean([x[k] for x in items])) for k in
                                    ("cosine","overlap2","mean_principal_angle_deg","entropy_rank_a","entropy_rank_b")}
                cells[role][name]["edge_correct"]=float(np.mean([x["correct"] for x in items]))
                cells[role][name]["actual_margin_abs_loss"]=float(np.mean([x["deletion"] for x in items]))
                cell = cells[role][name]
                cell["families"]=len({r["family"] for r in items})
                cell["rank90_a"]=float(np.mean([x["rank_a"]["90"] for x in items]))
                if "joint_rank" in items[0]:
                    cell["joint_rank_increment"] = {
                        str(p): float(np.mean([x["joint_rank"][str(p)] - (x["rank_a"][str(p)] + x["rank_b"][str(p)])/2 for x in items]))
                        for p in (80, 90, 95)
                    }
                    cell["first_order_mae_margin"] = float(np.abs(
                        np.array([x["linear_deletion"] for x in items]) -
                        np.array([x["signed_deletion"] for x in items])).mean())
                    cell["absolute_effect_mae_between_queries"] = float(np.mean([abs(x["deletion"][0]-x["deletion"][1]) for x in items]))
                cell["by_answer"] = {}
                for same in (True, False):
                    sample = [r for r in items if r["same_answer"] == same]
                    if sample:
                        cell["by_answer"][str(same).lower()] = {
                            "families": len({r["family"] for r in sample}),
                            "mean_signed_cosine": float(np.mean([r["cosine"] for r in sample])),
                            "mean_top2_overlap": float(np.mean([r["overlap2"] for r in sample])),
                        }
            family=defaultdict(dict)
            for r in rows:family[r["family"]][(r["case"],r["layer"])]=r
            left,right=("matched-rephrase","matched-different-fact") if role=="synthetic" else ("rephrase","different-fact")
            if not family:
                raise ValueError(f"{model} {role} has no independent families")
            baseline = [float(rs["rephrase",6]["correct"][0]) for rs in family.values()]
            cells[role]["full_baseline_query_accuracy"] = interval(baseline,.025,rng)
            for key in ("cosine","overlap2"):
                deltas = [np.mean([rs[left,i][key]-rs[right,i][key] for i in (6,12,18)]) for rs in family.values()]
                cells[role][left+"-minus-"+right+"-"+key]=interval(deltas,.025,rng)
                if key == "overlap2":
                    overlap_by_role[role] = np.asarray(deltas)
        if "natural-heldout" in overlap_by_role:
            a = overlap_by_role["natural-heldout"]
            b = overlap_by_role["synthetic"]
            draw_a = a[rng.integers(len(a), size=(20000,len(a)))].mean(1)
            draw_b = b[rng.integers(len(b), size=(20000,len(b)))].mean(1)
            lo,hi = np.quantile(draw_a-draw_b,[.025,.975])
            cells["natural_minus_synthetic_overlap_effect"] = {
                "mean":float(a.mean()-b.mean()),"lower":float(lo),"upper":float(hi),
                "n_natural":len(a),"n_synthetic":len(b)}
        out[model]=cells
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--public",type=Path,help="Phase 7 public evidence directory")
    for k in ("query","fixed370","native","geometry"):
        p.add_argument("--"+k,type=Path)
    for k in ("native370","language130","language370","visible"):
        p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    if a.public:
        a.query=a.public/"query_conditioned"
        a.fixed370=a.query/"fixed370"
        a.visible=a.query/"visible"
        a.geometry=a.public/"subspaces"
        a.native=a.public/"progressive_native/130/native"
        a.native370=a.public/"progressive_native/370/native"
        a.language130=a.native.parent/"language"
        a.language370=a.native370.parent/"language"
        if not a.native370.is_dir():
            a.native370=None
        if not (a.language130/"Full.json").is_file():
            a.language130=None
        if not (a.language370/"Full.json").is_file():
            a.language370=None
    elif not all((a.query,a.fixed370,a.geometry,a.native)):
        p.error("supply --public or all of --query, --fixed370, --geometry and --native")
    rng=np.random.default_rng(72603)
    results={}
    def merge(rows, control):
        fixed={(r["family"],r["far"]):r for r in control}
        assert len(fixed) == len(rows)
        for row in rows:
            ref=fixed[row["family"],row["far"]]
            assert row["full_correct"]==ref["full_correct"]
            row["candidates"].update(ref["candidates"])
    for model in (130,370):
        rows=read(a.query/f"query{model}/scores.json")
        if model == 370:
            merge(rows,read(a.fixed370/"scores.json"))
        if a.visible:
            merge(rows,read(a.visible/str(model)/"scores.json"))
        results[f"query{model}"]=query(rows,rng)
    results["native"]=native(a.native,rng,a.language130)
    if a.native370:
        results["native370"]=native(a.native370,rng,a.language370)
    results["geometry"]=geometry(a.geometry,rng)
    emit(a.output,results)


if __name__=="__main__":
    main()
