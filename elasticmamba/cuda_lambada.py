"""Discovery LAMBADA with explicit exclusion of prior experimental examples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

from .cuda_screen import build_native, cache_for, hash_file
from .inherited.scan_precision import enable
from .pilot_data import tokenizer_from
from .reference import Layout, Order


def text_hash(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def exclusions(root):
    full_text, token_text, files = set(), set(), 0
    for top in ("assets/data", "results"):
        for path in (root / top).rglob("*.jsonl"):
            # LAMBADA datasets and evaluation rows have distinctive file paths.
            if "lambada" not in str(path).lower() or path.stat().st_size > 100_000_000:
                continue
            files += 1
            with path.open() as source:
                for line in source:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "document_sha256" in row:
                        full_text.add(row["document_sha256"])
                    tokens = row.get("tokens")
                    if isinstance(tokens, list) and tokens and all(type(x) is int for x in tokens):
                        token_text.add(tuple(tokens))
                    if isinstance(row.get("text"), str):
                        full_text.add(text_hash(row["text"]))
    if not files or len(full_text) + len(token_text) < 64:
        raise ValueError("prior-use exclusion catalog is missing or incomplete")
    return full_text, token_text, files


def prepare(arrow, tokenizer, old, seed, count):
    full_text, token_text, analyzed_files = exclusions(old)
    dataset = Dataset.from_file(str(arrow))
    selected = []
    seen = set()
    for index in np.random.default_rng(seed).permutation(len(dataset)):
        text = dataset[int(index)]["text"].strip()
        key = text_hash(text)
        if key in full_text or key in seen or " " not in text:
            continue
        prefix, label = text.rsplit(" ", 1)
        encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
        tokens, target, whole = tuple(encode(prefix)), tuple(encode(" " + label)), tuple(encode(text))
        if whole != tokens + target or not target or not tokens or len(whole) > 512:
            continue
        if tokens in token_text or whole in token_text:
            continue
        seen.add(key)
        selected.append((int(index), key, tokens, target))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError("insufficient disjoint LAMBADA records")
    return selected, analyzed_files


@torch.inference_mode()
def evaluate(model, rows):
    out = []
    for index, digest, prefix, label in rows:
        ids = torch.tensor(prefix + label[:-1], device="cuda")[None]
        target = torch.tensor(label, device="cuda")
        cache = cache_for(model, 1, ids.shape[1])
        logits = model(ids, inference_params=cache, num_last_tokens=len(label)).logits[0]
        out.append({"dataset_index": index, "document_sha256": digest, "label_tokens": len(label),
                    "nll": float(F.cross_entropy(logits, target, reduction="sum")),
                    "correct": bool(torch.equal(logits.argmax(-1), target))})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--arrow", type=Path, required=True)
    p.add_argument("--exclude-root", type=Path, required=True)
    p.add_argument("--strategy", nargs="*", type=Path, default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=33543)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    tok = tokenizer_from(args.tokenizer)
    records, files = prepare(args.arrow, tok, args.exclude_root, args.seed, args.count)
    model = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    mixer = model.backbone.layers[0].mixer
    source = Layout(mixer.nheads, mixer.headdim, mixer.ngroups, mixer.d_state)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metadata.json").write_text(json.dumps({
        "arrow_sha256": hash_file(args.arrow), "tokenizer_sha256": hash_file(args.tokenizer),
        "weight_sha256": hash_file(args.model / "pytorch_model.bin"), "seed": args.seed, "count": len(records),
        "legacy_files_checked": files, "role": "discovery",
    }, indent=2))
    (args.output / "Native.json").write_text(json.dumps(evaluate(model, records), indent=2, allow_nan=False))
    for path in args.strategy:
        plan = json.loads(path.read_text())
        layouts = [Layout(h, source.head_dim, 1, source.state_dim) for h in plan["heads"]]
        orders = [Order(tuple(tuple(g) for g in row), (tuple(range(source.state_dim)),)) for row in plan["orders"]]
        candidate = build_native(model, source, layouts, orders)
        (args.output / path.name).write_text(json.dumps(evaluate(candidate, records), indent=2, allow_nan=False))
        del candidate


if __name__ == "__main__":
    main()
