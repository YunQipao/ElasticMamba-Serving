"""Historical QuAC supplement with genuine prior turns and bounded open generation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase9_data import contains, digest, encode, file_digest, normalize
from .phase9_eval import clustered, greedy, overlap_score, token_probabilities


QUAC_SHA256 = "09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378"
PASSAGE_TOKENS = 288
DIALOGUE_PROMPT_LIMIT = 384
ANSWER_TOKENS = 16


def honest_turn(turn):
    return f'\nQuestion: {turn["question"]}\nAnswer: {turn["orig_answer"]["text"]}'


def dialogue_cases(path, *, tok, limit):
    """Freeze document and turn selection without using model scores."""
    if file_digest(path) != QUAC_SHA256:
        raise ValueError("Expected the same released QuAC validation file used in Phase 8")
    text = json.loads(path.read_text())
    by_source = defaultdict(list)
    for article in text["data"]:
        cluster = digest("quac-article\n"+normalize(article["title"]))
        for para in article["paragraphs"]:
            body = para["context"]
            source = "Passage: "+body
            tokenized = tok.encode(source,add_special_tokens=False)
            passage = tokenized.ids[:PASSAGE_TOKENS]
            observed_end = tokenized.offsets[len(passage)-1][1]-len("Passage: ")
            if len(passage) < 64:
                continue
            turns = para["qas"]
            for i,turn in enumerate(turns[1:],1):
                true = turn["orig_answer"]
                answer = true["text"]
                start = true["answer_start"]
                if answer == "CANNOTANSWER" or not normalize(answer):
                    continue
                # The observed window is independent of the answer span.
                if start < 0 or start+len(answer) > observed_end or body[start:start+len(answer)] != answer:
                    continue
                target = encode(tok," "+answer)
                if not 1 <= len(target) <= ANSWER_TOKENS:
                    continue
                query = f'\nQuestion: {turn["question"]}\nAnswer:'
                before = "".join(map(honest_turn,turns[:i]))
                # Avoid exact answer leakage in prior turns or the current question.
                if contains(before+query,answer):
                    continue
                history = encode(tok,before+query)
                if len(passage)+len(history) > DIALOGUE_PROMPT_LIMIT:
                    continue
                aliases = list(dict.fromkeys([answer,*[row["text"] for row in turn["answers"]
                                      if row["text"]!="CANNOTANSWER" and normalize(row["text"])]]))
                by_source[i==1].append({"id":digest("quac-turn\n"+turn["id"]),"cluster":cluster,"turn":i+1,
                                        "history":history,"passage":passage,"prior_tokens":len(encode(tok,before)),
                                        "target":target,"answer":answer,"aliases":aliases})
    selected, seen = [],set()
    eligible = {kind:len({r["cluster"] for r in rows}) for kind,rows in by_source.items()}
    for key,n in ((True,limit//2),(False,limit-limit//2)):
        count = 0
        for row in sorted(by_source[key],key=lambda r:digest("quac-dialogue-v1\n"+r["id"])):
            if count == n:
                break
            if row["cluster"] in seen:
                continue
            seen.add(row["cluster"])
            selected.append(row)
            count += 1
        if count < n:
            raise ValueError(f"Only {count} eligible QuAC article clusters for second_turn={key}")
    return selected, {"source_sha256":QUAC_SHA256,"selected":len(selected),
                      "eligible_second_article_clusters":eligible[True],"eligible_later_article_clusters":eligible[False],
                      "turn_counts":dict(Counter(row["turn"] for row in selected)),
                      "answer_token_counts":dict(Counter(len(row["target"]) for row in selected)),
                      "max_passage_tokens":max(len(row["passage"]) for row in selected),
                      "max_prior_dialogue_tokens":max(row["prior_tokens"] for row in selected),
                      "scope":"historical answerable QuAC dialogue subset, no official open-span claim"}


def answer_choices(row,cases):
    gold_names = {normalize(a) for a in row["aliases"]}
    chosen = [row]
    unique = {tuple(row["target"])}
    pool = sorted((v for v in cases if v["cluster"]!=row["cluster"] and normalize(v["answer"]) not in gold_names),
                  key=lambda v:(abs(len(v["target"])-len(row["target"])),digest(v["id"]+row["id"])))
    for rival in pool:
        ids = tuple(rival["target"])
        if ids in unique:
            continue
        chosen.append(rival)
        unique.add(ids)
        if len(chosen)==4:
            break
    if len(chosen)!=4:
        raise ValueError("Too few length-matched QuAC distractors")
    order = sorted(chosen,key=lambda v:digest("quac-choices"+row["id"]+v["id"]))
    return [v["target"] for v in order],order.index(row)


@torch.inference_mode()
def score(model, cases, tokenizer, device, *, bases=None, max_new=16, batch=8, rank=True):
    start = time.perf_counter()
    scores = [{"id":r["id"],"cluster":r["cluster"],"turn":r["turn"],"answer_tokens":len(r["target"]),
               "prior_tokens":r["prior_tokens"],"passage_tokens":len(r["passage"])} for r in cases]
    choices = [answer_choices(r,cases) for r in cases] if rank else []
    for condition in ("correct","no_passage"):
        prompts = [(r["passage"] if condition=="correct" else [])+r["history"] for r in cases]
        predictions = greedy(model,prompts,tokenizer,device,bases=bases,max_new=max_new,batch=batch)
        for r,row,pred in zip(scores,cases,predictions):
            em, f1 = overlap_score(pred,row["aliases"])
            r[condition] = {"open_em":em,"open_f1":f1}
        if choices:
            pairs = [(prefix,target) for prefix,(options,_) in zip(prompts,choices) for target in options]
            probabilities = token_probabilities(model,pairs,device,bases,batch=batch)
            for i,(r,(_,gold)) in enumerate(zip(scores,choices)):
                means = [sum(lp)/len(lp) for lp in probabilities[4*i:4*i+4]]
                r[condition]["rank_correct"] = max(range(4),key=means.__getitem__)==gold
                r[condition]["rank_margin"] = means[gold] - max(x for j,x in enumerate(means) if j!=gold)
    rng = np.random.default_rng(94689)
    metrics = ["open_em","open_f1",*(("rank_correct","rank_margin") if choices else ())]
    summary = {}
    for key, group in (("all",scores),("second_turn",[r for r in scores if r["turn"]==2]),
                      ("later_turn",[r for r in scores if r["turn"]>2])):
        values = {c:{name:clustered(group,lambda r:r[c][name],rng) for name in metrics}
                  for c in ("correct","no_passage")}
        values["passage_difference"] = {name:clustered(group,lambda r:r["correct"][name]-r["no_passage"][name],rng)
                                        for name in metrics}
        summary[key] = values
    return {"scores":scores,"summary":summary,"wall_s":time.perf_counter()-start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quac","model","tokenizer","basis","ghost","output"):
        parser.add_argument("--"+name,type=Path,required=name in ("quac","tokenizer","output"))
    parser.add_argument("--evaluate",nargs="*",default=["full:full:"])
    parser.add_argument("--describe-only",action="store_true")
    parser.add_argument("--omit-rank",action="store_true")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--limit",type=int,default=48,choices=range(32,65))
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--max-new",type=int,default=16)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    cases, metadata = dialogue_cases(args.quac,tok=tok,limit=args.limit)
    if args.describe_only:
        emit(args.output,metadata)
        return
    if args.model is None or args.basis is None:
        parser.error("--model and --basis are required unless --describe-only")
    from .phase9_native import Models

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = Models(args.model,args.ghost,args.basis,args.device)
    result = {"metadata":metadata,"max_new":args.max_new,"runs":{}}
    for spec in args.evaluate:
        name,layout,adapter_path = spec.split(":",2)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+",name):
            raise ValueError("Use a short public result label for each requested checkpoint")
        model,bases = models.build(layout,train=bool(adapter_path))
        adapter_digest = None
        if adapter_path:
            adapter = torch.load(adapter_path,weights_only=True,map_location=args.device)
            if set(adapter)!=set(dict(model.named_parameters())):
                raise ValueError("Adapter does not match the requested physical layout")
            model.load_state_dict(adapter,strict=False)
            for layer in model.layers:
                layer.merge_bc()
            adapter_digest = file_digest(Path(adapter_path))
            del adapter
        job = score(model,cases,tok,args.device,bases=bases,max_new=args.max_new,batch=args.batch,
                    rank=not args.omit_rank)
        result["runs"][name] = {"layout":layout,"checkpoint_sha256":adapter_digest,**job}
        # Preserve each completed bounded result if another checkpoint is blocked.
        emit(args.output,result)


if __name__=="__main__":
    main()
