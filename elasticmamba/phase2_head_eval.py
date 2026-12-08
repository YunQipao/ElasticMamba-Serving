"""Evaluate an exact merged recovery adapter or the matching Full recovery control."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parametrize

from .checkpoint_gate import passes
from .cuda_recovery import install
from .cuda_screen import benchmark, build_native, compare_values, hash_file, logits_metrics, request
from .phase2_benchmark import state_gate
from .phase2_state import documents, emit, evaluate, prepare, recall
from .pilot_data import tokenizer_from
from .reference import Layout, Order


def build_selected(base, source, strategy):
    plan = json.loads(strategy.read_text())
    layouts = [Layout(h, source.head_dim, 1, source.state_dim) for h in plan["heads"]]
    orders = [Order(tuple(tuple(g) for g in row), (tuple(range(source.state_dim)),))
              for row in plan["orders"]]
    return build_native(base, source, layouts, orders)


def build_adapted(model, adapters):
    layers = [(layer.mixer.in_proj, layer.mixer.out_proj) for layer in model.backbone.layers]
    params = install(model)
    supplied = torch.load(adapters, map_location="cpu", weights_only=True)
    for target, value in zip(params, supplied, strict=True):
        if target.shape != value.shape:
            raise ValueError("supplied adapter does not match the exact structure")
        target.copy_(value)
    ids = torch.arange(12, device="cuda")[None]
    expected = model(ids).logits
    for pair in layers:
        for linear in pair:
            parametrize.remove_parametrizations(linear, "weight", leave_parametrized=True)
    merge = logits_metrics(model(ids).logits, expected)
    if not passes(merge):
        raise ValueError("merged adapter changed the model under the fixed numerical gate")
    return model, merge, sum(param.nbytes for param in supplied)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("adapter", "strategy", "books", "index", "packed-source", "quality"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--tier", default="Full")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prefill", type=int, default=128)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    model, source = prepare(args.model)
    merge = None
    adapter_bytes = 0
    if args.strategy:
        model = build_selected(model, source, args.strategy)
    if args.adapter:
        model, merge, adapter_bytes = build_adapted(model, args.adapter)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {"weights": hash_file(args.model / "pytorch_model.bin"), "merge": merge,
        "plan_sha256": hash_file(args.strategy) if args.strategy else None,
        "adapter_sha256": hash_file(args.adapter) if args.adapter else None, "adapter_bytes": adapter_bytes}
    if args.books:
        tok = tokenizer_from(args.tokenizer)
        docs, refs = documents(tok, args.books, args.index)
        row = evaluate(model, docs, list(recall(tok)), cached=True)
        row.update(provenance | {"documents": refs})
        emit(args.output, args.tier, row)
        return
    if args.strategy:
        if not args.quality or not json.loads(args.quality.read_text())["tiers"][args.tier]["quality_pass"]:
            raise ValueError("formal Head benchmarking requires the exact adapter's quality result")
    if args.packed_source:
        sys.path.insert(0, str(args.packed_source))
        from phase3b0r_packed import PackedMixer
        from .cuda_packed import packed_bytes, packed_variant
        packed = packed_variant(model, PackedMixer)
    rng = np.random.default_rng(236128 + args.round)
    ids = torch.as_tensor(rng.integers(0, model.lm_head.weight.shape[0],
                          size=(args.batch, args.prefill + args.decode)), device="cuda")
    short = ids[:4, :min(136, ids.shape[1])]
    split = min(args.prefill, 128)
    if args.packed_source:
        gate = compare_values(request(packed, short, split), request(model, short, split))
        weights = packed_bytes(packed)
        model = packed
    else:
        gate = state_gate(model, short, split)
        weights = sum(param.nbytes for param in model.parameters())
    row = provenance | {"gate": gate, "actual_model_bytes": weights, "batch": args.batch,
                        "precision": "FP32", "round": args.round, "prefill": args.prefill, "decode": args.decode}
    if gate["pass"]:
        torch.cuda.empty_cache()
        row["timing"] = benchmark(model, ids, args.prefill, 3)
    emit(args.output, f"{args.tier}-b{args.batch}-p{args.prefill}-d{args.decode}-r{args.round}", row)


if __name__ == "__main__":
    main()
