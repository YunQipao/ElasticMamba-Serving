"""State rank external validity and disjoint LAMBADA supplemental check."""
import argparse
import json
from zipfile import ZipFile

import numpy as np
from pathlib import Path

import torch

from .cuda_lambada import prepare as lambada_rows
from .cuda_screen import cache_for, hash_file
from .cuda_state_quality import wrap_subspaces
from .phase2_state import documents, emit, evaluate, prepare, recall
from .pilot_data import tokenizer_from


def piqa_tests(path, tok):
    with ZipFile(path) as archive:
        prompts = archive.read("physicaliqa-train-dev/dev.jsonl").splitlines()
        labels = archive.read("physicaliqa-train-dev/dev-labels.lst").splitlines()
    if len(prompts) != len(labels):
        raise ValueError("PIQA examples and labels disagree")
    selected = np.random.default_rng(531910).choice(len(prompts), size=256, replace=False)
    for sample in selected:
        raw = json.loads(prompts[sample])
        text = "Question: " + raw["goal"] + "\nAnswer:"
        prefix = tok.encode(text, add_special_tokens=False).ids
        options = [tok.encode(" " + raw[key], add_special_tokens=False).ids for key in ("sol1", "sol2")]
        yield int(sample), int(labels[sample]), prefix, options


def score_piqa(model, rows, native):
    out = []
    for sample, gold, prefix, options in rows:
        scores = []
        for label in options:
            tokens = torch.tensor(prefix + label[:-1], device="cuda")[None]
            target = torch.tensor(label, device="cuda")
            cache = cache_for(model, 1, tokens.shape[1]) if native else None
            logits = model(tokens, inference_params=cache, num_last_tokens=len(label)).logits[0]
            scores.append(float(torch.nn.functional.cross_entropy(logits, target)))
        out.append({"id": sample, "correct": int(np.argmin(scores)) == gold})
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "basis", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--books", type=Path)
    p.add_argument("--index", type=Path)
    p.add_argument("--arrow", type=Path)
    p.add_argument("--piqa", type=Path)
    p.add_argument("--exclude-root", type=Path)
    p.add_argument("--phase1", type=Path)
    p.add_argument("--ranks", type=int, nargs="+", default=[112])
    args = p.parse_args()
    tokenizer = tokenizer_from(args.tokenizer)
    base, shape = prepare(args.model)
    basis = torch.load(args.basis, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    meta = {"weights": hash_file(args.model / "pytorch_model.bin"),
            "basis": hash_file(args.basis), "tokenizer": hash_file(args.tokenizer)}
    if args.arrow:
        rows, count = lambada_rows(args.arrow, tokenizer, args.exclude_root, 831091, 256)
        excluded = {row["document_sha256"] for row in json.loads(args.phase1.read_text())}
        records = [row for row in rows if row[1] not in excluded][:128]
        if len(records) != 128:
            raise ValueError("insufficient unseen LAMBADA records")
        meta.update({"arrow": hash_file(args.arrow), "scope": "LAMBADA supplemental",
                     "excluded_phase1_file": hash_file(args.phase1), "old_files_checked": count})
    elif args.piqa:
        piqa = list(piqa_tests(args.piqa, tokenizer))
        meta.update({"data": hash_file(args.piqa), "scope": "PIQA validation supplemental",
                     "score": "mean next-token NLL over each candidate continuation"})
    else:
        docs, provenance = documents(tokenizer, args.books, args.index)
        memory = list(recall(tokenizer))
        meta.update({"documents": provenance, "scope": "same 130M sealed bank, external checkpoint"})
    emit(args.output, "metadata", meta)
    for rank in [shape.state_dim] + args.ranks:
        model = base if rank == shape.state_dim else wrap_subspaces(
            base, basis["q_dt"], [rank]*len(base.backbone.layers))
        native = model is base
        if args.arrow:
            results = []
            for index, digest, prefix, label in records:
                ids = torch.tensor(prefix + label[:-1], device="cuda")[None]
                target = torch.tensor(label, device="cuda")
                cache = cache_for(model, 1, ids.shape[1]) if native else None
                logits = model(ids, inference_params=cache, num_last_tokens=len(label)).logits[0]
                results.append({"id": index, "sha256": digest,
                    "correct": bool(torch.equal(logits.argmax(-1), target)),
                    "sum_nll": float(torch.nn.functional.cross_entropy(logits, target, reduction="sum")),
                    "tokens": len(label)})
        elif args.piqa:
            results = score_piqa(model, piqa, native)
        else:
            results = evaluate(model, docs, memory, cached=native)
            results.update({"ranks": [rank]*len(base.backbone.layers), "gate": None,
                            "full_rotation_gate_pass": None})
        emit(args.output, "Full" if native else f"BASS{rank}", results)
        print(f"Completed {rank}", flush=True)
        del model


if __name__ == "__main__":
    main()
