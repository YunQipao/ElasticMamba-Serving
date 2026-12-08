"""Paired state confirmation on frozen, independent document and recall families."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from torch.nn.functional import cross_entropy

from .checkpoint_gate import from_checkpoint
from .cuda_screen import (build_native, cache_for, compare_values, expected_cpu, hash_file,
                          logits_metrics, passes, request)
from .cuda_state_quality import ordered_coordinates, wrap_subspaces
from .inherited.scan_precision import enable
from .pilot_data import BOOKS, tokenizer_from
from .planning import allocate
from .reference import Layout, Order

SEED = 530219
FAMILIES = 640
DOCUMENTS = 64
DOMAINS = {
    "color": (("red", "blue", "green", "black"), "assigned color"),
    "number": (("1", "2", "3", "4"), "assigned number"),
    "relationship": (("sister", "brother", "mother", "father"), "listed relative"),
}
FILLER = "The archive was opened for a routine review. No further items were filed. "


def documents(tok, directory, index):
    exclude = {x for role in BOOKS.values() for x in role}
    rng = np.random.default_rng(SEED)
    rows, provenance, titles, contents = [], [], set(), set()
    for book in map(int, index.read_text().split()):
        path = directory / f"{book}.txt"
        if book in exclude or not path.is_file():
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
        parts = re.split(r"(?m)^\*\*\* (?:START|END) OF [^\n]+\*\*\*.*$", text)
        if len(parts) != 3:
            continue
        title = re.search(r"(?mi)^Title:\s*(.+)$", parts[0])
        lang = re.search(r"(?mi)^Language:\s*(.+)$", parts[0])
        if not title or not lang or lang[1].strip().lower() != "english":
            continue
        title = re.sub(r"\W+", "", title[1].lower())
        body = re.sub(r"\s+", " ", parts[1]).strip()
        sha = hashlib.sha256(body.encode()).hexdigest()
        if title in titles or sha in contents or len(body) < 16000:
            continue
        tokens = tok.encode(body, add_special_tokens=False).ids
        if len(tokens) < 4096:
            continue
        offset = int(rng.integers(1024, len(tokens) - 1024))
        rows.append((str(book), torch.tensor(tokens[offset:offset + 512])))
        provenance.append({"id": book, "sha256": hashlib.sha256(raw).hexdigest(), "offset": offset})
        titles.add(title)
        contents.add(sha)
        if len(rows) == DOCUMENTS:
            return rows, provenance
    raise ValueError(f"found {len(rows)} eligible documents, require {DOCUMENTS}")


def recall(tok):
    rng = np.random.default_rng(SEED + 1)
    for domain, (labels, concept) in DOMAINS.items():
        choices = [tok.encode(" " + label, add_special_tokens=False).ids for label in labels]
        if any(len(row) != 1 for row in choices):
            raise ValueError(f"{domain} has non-single-token choices")
        choices = [row[0] for row in choices]
        for family in range(FAMILIES):
            count = (5, 9)[(family // 4) % 2]
            style = (family // 8) % 3
            keys = rng.choice(np.arange(10000, 99999), size=count, replace=False)
            values = rng.integers(0, 4, size=count)
            values[0] = family % 4
            facts = list(zip(keys, (labels[v] for v in values)))
            if style == 0:
                lines = [f"File K{k}. The {concept} is {v}." for k, v in facts]
                query = f"\nFor file K{keys[0]}, the {concept} is"
            elif style == 1:
                lines = [f"Record Q{k} has {v} as its {concept}." for k, v in facts]
                query = f"\nQuestion: What is the {concept} in record Q{keys[0]}?\nAnswer:"
            else:
                lines = [f"In the register, entry H{k} has {concept}: {v}." for k, v in facts]
                query = f"\nEntry H{keys[0]}: {concept}:"
            for distance, filler in (("short", 0), ("long", 16)):
                prompt = "\n".join(lines) + "\n" + FILLER * filler + query
                ids = tok.encode(prompt, add_special_tokens=False).ids
                yield f"{domain}:{family}:{distance}", torch.tensor(ids), choices, int(values[0])


@torch.inference_mode()
def evaluate(model, docs, memory, *, cached):
    language = []
    recall_rows = []
    for start in range(0, len(docs), 4):
        group = docs[start:start + 4]
        ids = torch.stack([tokens for _, tokens in group]).cuda()
        cache = cache_for(model, len(ids), ids.shape[1]) if cached else None
        logits = model(ids, inference_params=cache).logits
        losses = cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none").sum(1)
        language.extend({"id": key, "sum_nll": loss, "tokens": ids.shape[1] - 1}
                        for (key, _), loss in zip(group, losses.tolist()))
    # Right padding cannot change the hidden vector at a valid position of this causal mixer.
    # Stably sort lengths to avoid padding a short prompt to the longest batch every time.
    memory = sorted(memory, key=lambda row: row[1].numel())
    for start in range(0, len(memory), 16):
        group = memory[start:start + 16]
        ids = torch.nn.utils.rnn.pad_sequence([row[1] for row in group], batch_first=True).cuda()
        ends = torch.tensor([row[1].numel() - 1 for row in group], device="cuda")
        indices = torch.arange(len(group), device="cuda")
        choices = torch.tensor([row[2] for row in group], device="cuda")
        gold = torch.tensor([row[3] for row in group], device="cuda")
        cache = cache_for(model, len(ids), ids.shape[1]) if cached else None
        hidden = model.backbone(ids, inference_params=cache)[indices, ends]
        scores = model.lm_head(hidden).gather(1, choices)
        correct = (scores.argmax(1) == gold).tolist()
        losses = cross_entropy(scores, gold, reduction="none").tolist()
        recall_rows.extend({"id": row[0], "correct": ok, "nll": loss, "prompt_tokens": row[1].numel()}
                           for row, ok, loss in zip(group, correct, losses))
    return {"language": language, "memory": recall_rows}


def emit(output, name, row):
    (output / f"{name}.json").write_text(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def prepare(model_path):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    base = MambaLMHeadModel.from_pretrained(str(model_path), device="cuda", dtype=torch.float32).eval()
    m = base.backbone.layers[0].mixer
    return base, Layout(m.nheads, m.headdim, m.ngroups, m.d_state)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "books", "index", "ghost", "basis", "protected", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--tiers", nargs="+", default=("Full", "Ghost112", "BASS112", "SPAR112"),
                        choices=("Full", "Ghost112", "BASS112", "SPAR112", "Ghost96", "BASS96", "Ghost64", "BASS64"))
    parser.add_argument("--compact", action="store_true", help="evaluate the matched compact inference path")
    args = parser.parse_args()
    exact = {
        "ghost": "25ea462d4ee046465e6d233e8851f1d16e98fad60e5a10b6401fe9778a92bbda",
        "basis": "90d0226f419cc42672dd2a880cf7931f191a7d7c34086f6f0fa787575e44cf3e",
        "protected": "0546a1489843c7bdb244052f34bf33ac9d9d29addd79bdff3f5ed43756f46aa3",
    }
    for name, digest in exact.items():
        if hash_file(getattr(args, name)) != digest:
            raise ValueError(f"frozen {name} input digest mismatch")
    tok = tokenizer_from(args.tokenizer)
    docs, provenance = documents(tok, args.books, args.index)
    memory = list(recall(tok))
    args.output.mkdir(parents=True, exist_ok=False)
    emit(args.output, "metadata", {"seed": SEED, "families": FAMILIES, "documents": provenance,
         "index": hash_file(args.index), "weights": hash_file(args.model / "pytorch_model.bin"),
         "tokenizer": hash_file(args.tokenizer), "mapping": exact})
    base, source = prepare(args.model)
    layers = len(base.backbone.layers)
    rotations = torch.load(args.basis, map_location="cpu", weights_only=True)
    bases = [q.float() for q in rotations["q_dt"]]
    protected = json.loads(args.protected.read_text())["protected_layers"]
    allocated = allocate([np.asarray(s)**2 for s in rotations["singular_values_dt"]],
                         layers*112, anchors=protected, minimum=2)
    coordinates = ordered_coordinates(json.loads(args.ghost.read_text()), source.state_dim)
    orders = [Order((tuple(range(source.heads)),), (row,)) for row in coordinates]
    ids = docs[0][1][:17][None].cuda()
    full_rotation_gate = None
    if any(name.startswith(("BASS", "SPAR")) for name in args.tiers):
        rotation = wrap_subspaces(base, bases, [source.state_dim]*layers)
        full_rotation_gate = logits_metrics(rotation(ids).logits, base(ids).logits)
        emit(args.output, "rotation-gate", full_rotation_gate)
        del rotation
    for tier in args.tiers:
        print(f"Starting {tier}", flush=True)
        gate = None
        cached = True
        rank = int(re.search(r"\d+", tier)[0]) if tier != "Full" else source.state_dim
        ranks = [rank]*layers
        if tier == "Full":
            model = base
        elif tier.startswith("Ghost"):
            shape = Layout(source.heads, source.head_dim, source.groups, rank)
            model = build_native(base, source, shape, orders)
            cfg = json.loads((args.model / "config.json").read_text())
            checkpoint = from_checkpoint(args.model / "pytorch_model.bin", cfg)
            gate = compare_values(request(model, ids, 12),
                                  expected_cpu(checkpoint, cfg, source, shape, orders, ids.cpu(), 12))
            del checkpoint
        else:
            if tier == "SPAR112":
                ranks = list(allocated)
            cached = args.compact
            if cached:
                from .phase2_compact import build_compact
                model = build_compact(base, bases, ranks)
                gate = logits_metrics(model(ids, inference_params=cache_for(model, len(ids), ids.shape[1])).logits,
                                      model(ids).logits)
                gate["pass"] = passes(gate)
            else:
                model = wrap_subspaces(base, bases, ranks)
        split, prompt, _, _ = memory[0]
        first = prompt[None].cuda()
        cache = cache_for(model, 1, first.shape[1]) if cached else None
        full = model(first, inference_params=cache).logits[:, -1]
        cache = cache_for(model, 1, first.shape[1] + 17) if cached else None
        padded = torch.nn.functional.pad(first, (0, 17))
        last = model.lm_head(model.backbone(padded, inference_params=cache)[:, first.shape[1] - 1])
        gather_gate = logits_metrics(last, full)
        if not passes(gather_gate):
            emit(args.output, f"{tier}-gather-failure", gather_gate)
            raise ValueError(f"padded gathering failed for {split} using {tier}")
        row = evaluate(model, docs, memory, cached=cached)
        row.update({"ranks": ranks, "cached": cached, "gate": gate, "gather_gate": gather_gate,
                    "full_rotation_gate_pass": passes(full_rotation_gate) if tier.startswith(("BASS", "SPAR")) else None})
        emit(args.output, tier, row)
        print(f"Completed {tier}", flush=True)
        del model


if __name__ == "__main__":
    main()
