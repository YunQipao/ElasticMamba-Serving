"""Controlled data and parameter ablations for native Mamba2 state learning."""
import argparse
from collections import Counter
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase5_confirmation import lambada_score
from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_native import adapt, sync
from .phase7_native_language import sha256
from .phase8_data import Family, Prompt, encode, examples, padded_batch


def order_for(ghost, bass):
    if ghost:
        return [r+sorted(set(range(128))-set(r)) for r in coordinates(ghost, 112)]
    d = torch.load(bass, weights_only=True, map_location="cpu")
    return [(q.square()*s.clamp_min(0)).sum(-1).argsort(descending=True).tolist()
            for q,s in zip(d["q_dt"],d["singular_values_dt"])]


def allocate_parameters(model, extent):
    adapt(model)
    for layer in model.layers:
        if extent in ("retention", "output"):
            for name in ("a", "dt_bias"):
                value = layer._buffers.pop(name)
                layer.register_parameter(name, nn.Parameter(value.clone()))
        if extent == "output":
            value = layer._buffers.pop("gate_gamma")
            layer.register_parameter("gate_gamma", nn.Parameter(value.clone()))
            w = layer.w_out
            layer.adapted["w_out_a"] = nn.Parameter(torch.empty(4,w.size(1),device=w.device).uniform_(
                -w.size(1)**-.5,w.size(1)**-.5))
            layer.adapted["w_out_b"] = nn.Parameter(torch.zeros(w.size(0),4,device=w.device))


@torch.inference_mode()
def score(model, data, device, *, fast=False, bases=None):
    scores = {}
    for role, raw in data["prompts"].items():
        if fast and role != "discovery-qa":
            continue
        if not fast and role == "discovery-qa":
            continue
        ordered = sorted((Prompt(**r) for r in raw),
                         key=lambda p: len(p.ids))
        result = []
        for start in range(0,len(ordered),12):
            rows = ordered[start:start+12]
            ids,end,choices,gold = padded_batch(rows,device)
            logits = model(ids, positions=end, choices=choices, bases=bases)
            pred = logits.argmax(-1).tolist()
            loss = F.cross_entropy(logits,gold,reduction="none").tolist()
            for p,y,nll in zip(rows,pred,loss):
                result.append({"family":p.family,"cluster":data["qa_clusters"].get(p.family,p.family),
                               "domain":p.domain,"condition":p.condition,"tokens":len(p.ids),
                               "correct":y==p.gold,"nll":nll})
        scores[role] = result

    words = data["language_discovery"][:16] if fast else data["language_eval"]
    result = []
    for i in range(0,len(words),4):
        rows = words[i:i+4]
        n = max(len(ids) for _,_,ids in rows)
        ids = torch.tensor([t+[0]*(n-len(t)) for _,_,t in rows], device=device)
        loss = F.cross_entropy(model(ids[:,:-1],bases=bases).transpose(1,2), ids[:,1:],reduction="none")
        result.extend({"family":key,"cluster":cluster,"tokens":len(t)-1,"nll":float(l[:len(t)-1].mean())}
                      for (key,cluster,t),l in zip(rows,loss))
    scores["language"] = result
    if not fast:
        scores["lambada"] = lambada_score(model,data["lambada"],device,bases=bases)
    return scores


def natural_train(tok, family, kind, rng):
    if kind in ("qa", "multi"):
        return next(p for p in examples(tok,family,"real")
                    if p.condition == ("near" if kind == "qa" else "multi"))
    data = family.contexts[kind]
    answer = data[-1]
    # Four options match the factual objectives; choose decoys drawn from this
    # passage, independently of position other than excluding the target.
    decoys = sorted(set(data[:-1])-{answer})
    choices = tuple(int(t) for t in rng.permutation([answer,*rng.choice(decoys,3,replace=False)]))
    return Prompt(family.key,"natural",kind,tuple(data[:-1]),choices,choices.index(answer))


def train(model, teacher, tok, data, a, recipe, rank, seed, extent, steps):
    torch.manual_seed(seed)
    allocate_parameters(model,extent)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4)
    lm_rng = np.random.default_rng(seed)
    task_rng = np.random.default_rng(seed+17)
    docs = data["language_train"]
    starts = [(i,pos) for i,d in enumerate(docs) for pos in range(0,len(d)-129,128)]
    synthetic = [Family(**r) for r in data["synth_train"]]
    natural = [Family(**r) for r in data["squad_train"]]
    tag = f"{recipe}-{rank}-{seed}-{extent}"
    costs = Counter()
    curve = []
    teacher_s = 0.
    start = time.perf_counter()
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    gpu_peak = 0
    for step in range(1,steps+1):
        if step % 4 != 0 or recipe == "A":
            points = [starts[i] for i in lm_rng.integers(len(starts),size=4)]
            ids = torch.tensor([docs[i][p:p+129] for i,p in points],device=a.device)
            if step % 4:
                fn = lambda m: m(ids[:,:-1])
                answer = ids[:,1:]
            else:
                position = torch.full((len(ids),),127,device=a.device)
                fn = lambda m: m(ids[:,:-1],positions=position)
                answer = ids[:,128]
            costs["shared_language" if step % 4 else "extra_language"] += answer.numel()
        else:
            # Advance the language sampler in every arm to keep the other LM
            # batches paired despite A using its sparse slot for vocabulary KD.
            lm_rng.integers(len(starts),size=4)
            if recipe == "D":
                rows = [natural_train(tok,natural[i],kind,task_rng) for i,kind in zip(
                    task_rng.integers(len(natural),size=4),("qa","multi","continuation","reconstruction"))]
                for row in rows:
                    label = {"near":"natural_qa","multi":"natural_qa"}.get(row.condition,row.condition)
                    costs[label] += 1
            else:
                rows = []
                for index,i in enumerate(task_rng.integers(len(synthetic),size=4)):
                    candidates = list(examples(tok,synthetic[i],
                                      "fixed" if recipe=="B" else ("narrative" if index%2 else "table")))
                    n = (step//4+index) % (2 if recipe=="B" else len(candidates))
                    rows.append(candidates[n])
                costs["synthetic_qa"] += len(rows)
            ids,positions,choices,answer = padded_batch(rows,a.device)
            fn = lambda m: m(ids,positions=positions,choices=choices)
            costs["task_context_tokens"] += sum(len(r.ids) for r in rows)
        costs["supervised"] += answer.numel()
        sync(a.device)
        t = time.perf_counter()
        with torch.no_grad():
            targets = fn(teacher).log_softmax(-1)
        sync(a.device)
        teacher_s += time.perf_counter()-t
        logits = fn(model)
        nll = F.cross_entropy(logits.flatten(0,-2),answer.flatten())
        kd = F.kl_div(logits.log_softmax(-1),targets,reduction="none",log_target=True).sum(-1).mean()
        loss = .75*nll + .25*kd
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        value = float(loss.detach())
        del targets,logits,nll,kd,loss
        if step % 128 == 0:
            curve.append([step,value])
            print(tag,step,value,flush=True)
        if step in (84,680,steps):
            if a.device == "cuda":
                gpu_peak = max(gpu_peak,torch.cuda.max_memory_allocated())
            name = f"{tag}-{step}"
            emit(a.output/f"{name}-train.json",{"counts":dict(costs),"teacher_s":teacher_s,
                "wall_s":time.perf_counter()-start,"trainable":sum(p.numel() for p in model.parameters()),
                "peak_training_bytes":gpu_peak or None,"curve":curve})
            emit(a.output/f"{name}-discovery.json",score(model,data,a.device,fast=True))
            if step >= 680 or step == steps:
                path = a.output/f"{name}.pt"
                torch.save({k:v.detach().cpu() for k,v in model.named_parameters()},path)
                if step >= 680:
                    emit(a.output/f"{name}-quality.json",{"checkpoint_sha256":sha256(path),
                        "scores":score(model,data,a.device)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","tokenizer","data","output"):
        p.add_argument("--"+k,type=Path,required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ghost",type=Path)
    g.add_argument("--bass-order",type=Path)
    p.add_argument("--basis",type=Path)
    p.add_argument("--historical",type=Path)
    p.add_argument("--runs",nargs="*",default=[])
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--device",default="cuda")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = json.loads(a.data.read_text())
    tok = Tokenizer.from_file(str(a.tokenizer))
    order = order_for(a.ghost,a.bass_order)
    weights,count = checkpoint(a.model,a.device)
    teacher = ReferenceMamba(weights,count)
    a.output.mkdir(parents=True,exist_ok=True)

    def build(rank):
        return ReferenceMamba(weights,count,[r[:rank] for r in order])

    if a.baseline:
        for tag,model in (("full",teacher),("untrained",build(112))):
            print("baseline",tag,flush=True)
            emit(a.output/f"{tag}-quality.json",{"scores":score(model,data,a.device)})
        if a.basis:
            basis = torch.load(a.basis,map_location="cpu",weights_only=True)["q_dt"]
            maps = [q[:,:112].to(a.device) for q in basis]
            emit(a.output/"bass-quality.json",{"scores":score(teacher,data,a.device,bases=maps)})
        if a.historical:
            for path in sorted(a.historical.glob("*.pt")):
                if not path.stem.startswith(("direct","full-adapt")):
                    continue
                print("historical",path.stem,flush=True)
                model = build(128 if path.stem.startswith("full-adapt") else 112)
                adapt(model)
                supplied = torch.load(path,weights_only=True,map_location=a.device)
                assert set(supplied) == set(dict(model.named_parameters()))
                model.load_state_dict(supplied,strict=False)
                emit(a.output/f"phase7-{path.stem}-quality.json",{"scores":score(model,data,a.device),
                                                                  "checkpoint_sha256":sha256(path)})
    for item in a.runs:
        recipe,rank,seed,extent,steps = item.split(":")
        print("train",item,flush=True)
        train(build(int(rank)),teacher,tok,data,a,recipe,int(rank),int(seed),extent,int(steps))


if __name__ == "__main__":
    main()
