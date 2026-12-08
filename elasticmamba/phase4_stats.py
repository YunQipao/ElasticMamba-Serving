"""Paired comparisons across three fact domains and two query distances."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from .phase2_stats import bounds


def pair(full, candidate, alpha=None):
    def docs(data):
        return {r["id"]:r["sum_nll"]/r["tokens"] for r in data["language"]}

    def recalls(data):
        return {r["id"]:int(r["correct"]) for r in data["memory"]}

    fd, cd, fr, cr = docs(full), docs(candidate), recalls(full), recalls(candidate)
    if fd.keys() != cd.keys() or fr.keys() != cr.keys():
        raise ValueError("incomplete paired evidence")
    diff = np.array([cd[k]-fd[k] for k in sorted(fd)])
    m = {"full_nll": float(np.mean(list(fd.values()))), "delta_nll": float(diff.mean()),
         "docs":len(diff), "memory":{}}
    if alpha is not None:
        m["upper"] = bounds(diff, alpha, 420020, upper=True)[1]
    for i, domain in enumerate(("color","number","relationship")):
        for j, clock in enumerate(("near","far")):
            ids = sorted(k for k in fr if k.startswith(domain+":") and k.endswith(":"+clock))
            f, c = [np.array([records[k] for k in ids],dtype=float) for records in (fr,cr)]
            delta = c-f
            row = {"n":len(ids),"full":float(f.mean()),"candidate":float(c.mean()),"delta":float(delta.mean())}
            if alpha is not None:
                row["lower"] = bounds(delta,alpha,420043+2*i+j,bounded=True)[1]
                row["full_lower"] = bounds(f,.05/6,420063+2*i+j,bounded=True)[1]
            m["memory"][f"{domain}-{clock}"] = row
    if alpha is not None:
        m["pass"] = m["upper"] <= .1 and all(v["lower"] >= -.05 and v["full_lower"] > .25
                                            for v in m["memory"].values())
    else:
        m["screen_pass"] = m["delta_nll"] <= .1 and all(v["delta"] >= -.1000001 for v in m["memory"].values())
    return m


def speed(result):
    b = result.get("screen_graph")
    if not b or not b["graph_pass"]:
        return None
    a = b["timing"]["graph"]
    row = {x:median(r[x] for r in a) for x in ("ttft_ms","tpot_ms","request_ms")}
    row.update({"weight_bytes": b["weight_bytes"],"cache_bytes":b["cache_bytes"],
                "peak_allocated_bytes":b["peak_allocated_mixed_process"]})
    if "profile" in result:
        for kind in ("prefill","decode"):
            p = result["profile"][kind]
            row[f"{kind}_event_ms"] = p["gpu_ms"]
            rows = p.get("operators",[])
            row[f"{kind}_launches"] = sum(x["calls"] for x in rows if x["name"]=="cudaLaunchKernel")
            row[f"{kind}_matmul_us"] = sum(x["self_gpu_us"] for x in rows if x["name"] in ("aten::mm","aten::bmm"))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("candidates",type=Path,nargs="+")
    p.add_argument("--confirm",action="store_true")
    a=p.parse_args()
    full=json.loads(a.reference.read_text())
    result={}
    for path in a.candidates:
        d=json.loads(path.read_text())
        if not isinstance(d,dict):
            continue
        row = {"quality":pair(full,d,.05/(7*len(a.candidates)) if a.confirm else None)
               if "language" in d else None, "gate":d.get("gate",{}).get("pass"),
               "full_rotation_gate":d.get("native_full_gate",{}).get("pass"),
               "weight_and_buffer_bytes":d.get("weight_and_buffer_bytes"),
               "timing":speed(d)}
        if any(v is not None for v in row.values()):
            result[path.stem]=row
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
