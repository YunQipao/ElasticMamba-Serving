"""Complete-answer and context-dependence evaluation on held-out QA sources."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase9_data import digest, normalize


def read_fixture(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path,"rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def positioned_batch(prompts, device):
    width = max(len(prompt) for prompt in prompts)
    return torch.tensor([p+[0]*(width-len(p)) for p in prompts],device=device), torch.tensor(
        [len(p)-1 for p in prompts],device=device)


@torch.inference_mode()
def token_probabilities(model, paired, device, bases=None, *, batch=8):
    """Return log P of each target token from causal positions, using the full vocabulary."""
    result = [None]*len(paired)
    order = sorted(range(len(paired)),key=lambda i:len(paired[i][0])+len(paired[i][1]))
    for start in range(0,len(order),batch):
        ix = order[start:start+batch]
        examples = [paired[i] for i in ix]
        inputs = [p+t[:-1] for p,t in examples]
        ids, end = positioned_batch(inputs,device)
        n = max(len(tokens) for _,tokens in examples)
        positions = []
        targets = []
        for p,t in examples:
            valid = len(t)
            positions.append([len(p)-1+j for j in range(valid)] + [len(p)+valid-2]*(n-valid))
            targets.append(t+[0]*(n-valid))
        logits = model(ids,positions=torch.tensor(positions,device=device),bases=bases)
        correct_tokens = torch.tensor(targets,device=device)
        picked = F.log_softmax(logits.float(),dim=-1).gather(-1,correct_tokens.unsqueeze(-1)).squeeze(-1)
        for i,row,(_,target) in zip(ix,picked.tolist(),examples):
            result[i] = row[:len(target)]
    return result


def overlap_score(prediction, answers):
    pred = normalize(prediction).split()
    em, f1 = 0.0,0.0
    for answer in answers:
        gold = normalize(answer).split()
        common = sum((Counter(pred)&Counter(gold)).values())
        em = max(em,float(pred==gold))
        f1 = max(f1, 2*common/(len(pred)+len(gold)) if pred or gold else 1.0)
    return em,f1


@torch.inference_mode()
def greedy(model, prompts, tokenizer, device, *, bases=None, max_new=12, batch=8):
    result = []
    eos = tokenizer.token_to_id("<|endoftext|>")
    for start in range(0,len(prompts),batch):
        batch_prompts = prompts[start:start+batch]
        answers = [[] for _ in batch_prompts]
        finished = [False for _ in batch_prompts]
        for _ in range(max_new):
            rows = [p+y for p,y in zip(batch_prompts,answers)]
            ids,positions = positioned_batch(rows,device)
            next_tokens = model(ids,positions=positions,bases=bases).argmax(-1).tolist()
            for i,k in enumerate(next_tokens):
                if finished[i]:
                    continue
                if k==eos:
                    finished[i] = True
                    continue
                answers[i].append(k)
                text = tokenizer.decode(answers[i],skip_special_tokens=False)
                if "\n" in text:
                    finished[i] = True
            if all(finished):
                break
        result.extend(tokenizer.decode(x,skip_special_tokens=False).split("\n",1)[0].strip() for x in answers)
    return result


def _accuracy(values, rng):
    values = np.asarray(values,dtype=np.float64)
    if not len(values):
        return {"n":0,"mean":None,"lo95":None,"hi95":None}
    ms = values[rng.integers(len(values),size=(4000,len(values)))].mean(axis=1)
    lo,hi = np.quantile(ms,(.025,.975))
    return {"n":int(len(values)),"mean":float(values.mean()),"lo95":float(lo),"hi95":float(hi)}


def clustered(records, getter, rng):
    clusters = defaultdict(list)
    for row in records:
        val = getter(row)
        if val is not None:
            clusters[row["cluster"]].append(val)
    return _accuracy([float(np.mean(x)) for x in clusters.values()],rng)


def summarize(records):
    per_source = defaultdict(list)
    rng = np.random.default_rng(92981)
    for record in records:
        per_source[record["source"]].append(record)
    reports = {}
    for source,rows in sorted(per_source.items()):
        conditions = sorted({name for r in rows for name in r["scores"]})
        result = {"items":len(rows),"clusters":len({x["cluster"] for x in rows})}
        for condition in conditions:
            result[condition] = {metric:clustered(rows,lambda r:r["scores"].get(condition,{}).get(metric),rng)
                                 for metric in ("rank_correct","first_correct","original_margin","open_em","open_f1")}
        for condition in ("none","unrelated","far"):
            result[f"correct_minus_{condition}"] = {
                metric:clustered(rows,lambda r:r["scores"]["correct"][metric]-r["scores"][condition][metric]
                                 if condition in r["scores"] else None,rng)
                for metric in ("rank_correct","first_correct","original_margin")}
        result["counterfactual_flip"] = clustered(rows,lambda r:r.get("counterfactual_flip"),rng)
        result["continuation_nll"] = clustered(rows,lambda r:r["continuation_nll"],rng)
        answer_counts = Counter(r["answer_tokens"] for r in rows)
        result["answer_tokens"] = dict(sorted(answer_counts.items()))
        reports[source] = result
    return reports


def _evaluate_split(model, rows, tokenizer, device, bases, open_limit, batch):
    jobs = []
    references = []
    for row in rows:
        for condition, history in row["histories"].items():
            references.append((row,condition,history+row["suffix"]))
            jobs.extend((history+row["suffix"],a) for a in row["choices"])
    probabilities = token_probabilities(model,jobs,device,bases,batch=batch)
    results = [{"id":r["id"],"cluster":r["cluster"],"family":r["family"],"source":r["source"],
                "answer_tokens":len(r["choices"][r["gold"]]),
                "candidate_lengths":[len(x) for x in r["choices"]],"scores":{}} for r in rows]
    by_id = {r["id"]:r for r in results}
    for i,(row,condition,prompt) in enumerate(references):
        candidates = probabilities[4*i:4*i+4]
        means = [sum(lp)/len(lp) for lp in candidates]
        first = [lp[0] for lp in candidates]
        answer = row["counterfactual_gold"] if condition=="counterfactual" else row["gold"]
        original = row["gold"]
        best = max(range(4),key=means.__getitem__)
        first_best = max(range(4),key=first.__getitem__)
        by_id[row["id"]]["scores"][condition] = {
            "rank_correct":best==answer,"first_correct":first_best==answer,
            "original_correct":best==original,
            "original_margin":means[original]-max(x for j,x in enumerate(means) if j!=original),
            "mean_logp":means,"first_logp":first,"context_tokens":len(prompt)-len(row["suffix"])}
    for row in results:
        if "counterfactual" in row["scores"]:
            row["counterfactual_flip"] = (row["scores"]["correct"]["rank_correct"] and
                                           row["scores"]["counterfactual"]["rank_correct"])
    tail = token_probabilities(model,[(r["histories"]["correct"],r["continuation"]) for r in rows],
                               device,bases,batch=batch)
    for row,lp in zip(results,tail):
        row["continuation_nll"] = -sum(lp)/len(lp)
        row["continuation_tokens"] = len(lp)
    selected = defaultdict(list)
    for row in sorted(rows,key=lambda row:digest("greedy\n"+row["id"])):
        if len(selected[row["source"]]) < open_limit:
            selected[row["source"]].append(row)
    for choices in selected.values():
        if not choices:
            continue
        # Never pass choice strings, source label, or a teacher-forced answer into generation.
        prompts = [r["histories"]["correct"]+r["suffix"] for r in choices]
        for row,pred in zip(choices,greedy(model,prompts,tokenizer,device,bases=bases,batch=batch)):
            scores = by_id[row["id"]]["scores"]["correct"]
            scores["open_em"],scores["open_f1"] = overlap_score(pred,row["aliases"])
    return results


def evaluate(model, fixture, tokenizer, device, *, bases=None, splits=("blind","validation"),
             open_limit=16, batch=8):
    if not isinstance(fixture,dict):
        fixture = read_fixture(fixture)
    start = time.perf_counter()
    scores = {split:_evaluate_split(model,fixture["eval"][split],tokenizer,device,bases,open_limit,batch)
              for split in splits}
    return {"scores":scores,"summary":{k:summarize(v) for k,v in scores.items()},
            "wall_s":time.perf_counter()-start,
            "scoring":{"rank":"arithmetic mean of complete answer token log probabilities",
                       "first":"highest first answer token probability among four unique token choices",
                       "open":"greedy, no choices in prompt, no answer prefix, at most 12 tokens; stop on newline or EOS",
                       "confidence":"95% percentile bootstrap of equal-weight document clusters",
                       "blind":"never used for data selection, stopping or optimization"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","tokenizer","data","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--splits",nargs="+",default=("validation","blind"))
    parser.add_argument("--open-limit",type=int,default=16)
    parser.add_argument("--batch",type=int,default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    weights,layers = checkpoint(args.model,args.device)
    model = ReferenceMamba(weights,layers).eval()
    result = evaluate(model,args.data,tokenizer,args.device,splits=args.splits,
                      open_limit=args.open_limit,batch=args.batch)
    emit(args.output,result)


if __name__ == "__main__":
    main()
