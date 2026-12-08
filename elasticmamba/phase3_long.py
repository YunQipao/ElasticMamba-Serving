"""Independent far-recall comparison for the frozen FP32 State112 plans."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cuda_screen import hash_file
from .phase2_state import DOMAINS, emit, evaluate, prepare
from .phase2_compact import build_compact
from .phase2_stats import bounds
from .pilot_data import tokenizer_from


def make_rows(tok):
    rng = np.random.default_rng(731881)
    for domain, (labels, field) in DOMAINS.items():
        options = [tok.encode(" "+word, add_special_tokens=False).ids for word in labels]
        if not all(len(x) == 1 for x in options):
            raise ValueError("non-single token answers")
        for i in range(512):
            keys = rng.choice(np.arange(100000, 900000), (8,16)[(i//4)%2], replace=False)
            assignments = rng.integers(0,4,len(keys))
            target = i%4
            assignments[0] = target
            statements = [f"Ticket {key}: the {field} recorded in the ledger is {labels[label]}."
                          for key,label in zip(keys,assignments)]
            if (i//8)%2:
                query = f"\nRead back the {field} of ticket {keys[0]}. Response:"
            else:
                query = f"\nAccording to the ledger for ticket {keys[0]}, the {field} was"
            for name, repeat in (("near",0),("far",40)):
                prompt = "\n".join(statements) + "\n" + ("The ledger was moved to another shelf. " * repeat) + query
                yield f"{domain}:{i}:{name}", torch.tensor(tok.encode(prompt,add_special_tokens=False).ids), [v[0] for v in options],target


def analyze(full, candidate):
    f = {r["id"]:r for r in full}
    c = {r["id"]:r for r in candidate}
    if f.keys() != c.keys():
        raise ValueError("cannot pair long recall")
    out = {}
    for i,domain in enumerate(DOMAINS):
        for ratio, distance in enumerate(("near","far")):
            ids = [f"{domain}:{j}:{distance}" for j in range(512)]
            fs = np.array([f[key]["correct"] for key in ids],dtype=float)
            cs = np.array([c[key]["correct"] for key in ids],dtype=float)
            mean, lower = bounds(cs-fs,.05/6,731980 + i*2+ratio,bounded=True)
            acc, chance_bound = bounds(fs,.05/6,732005+i*2+ratio,bounded=True)
            out[f"{domain}-{distance}"] = {"full":acc,"candidate":float(cs.mean()),"delta":mean,
                          "lower":lower,"full_lower":chance_bound,"pass":lower>=-.05 and chance_bound>.25,
                          "median_prompt_tokens":float(np.median([f[key]["prompt_tokens"] for key in ids]))}
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model","basis","tokenizer","plans","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--spar",action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    base,_ = prepare(args.model)
    q = torch.load(args.basis,weights_only=True,map_location="cpu")["q_dt"]
    rows = list(make_rows(tokenizer_from(args.tokenizer)))
    sets = {"BASS112":[112]*len(q)}
    if args.spar:
        sets["SPAR112"] = json.loads(args.plans.read_text())["SPAR112"]
    metadata = {"model":args.model.name,"weights":hash_file(args.model/"pytorch_model.bin"),
                "basis":hash_file(args.basis),"seed":731881,"families_per_domain":512}
    emit(args.output,"metadata",metadata)
    full = evaluate(base,[],rows,cached=True)["memory"]
    emit(args.output,"Full",full)
    for name,ranks in sets.items():
        tier = build_compact(base,q,ranks,share_weights=True)
        result = evaluate(tier,[],rows,cached=True)["memory"]
        emit(args.output,name,result)
        emit(args.output,f"{name}-summary",analyze(full,result))


if __name__ == "__main__":
    main()
