"""Paired Head shape screening with the exact calibrated plans and inherited Packed."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint_gate import fp32_distance, passes
from .cuda_packed import packed_bytes, packed_variant
from .cuda_screen import build_native, cache_for, compare_values, request, snapshot
from .phase2_state import emit, prepare
from .reference import Layout, Order


def paired_timing(full, compact, ids, prefill):
    plans = []
    for model in (full, compact):
        cache = cache_for(model, len(ids), ids.shape[1])

        def prompt(model=model, cache=cache):
            cache.seqlen_offset = 0
            for pair in cache.key_value_memory_dict.values():
                for t in pair:
                    t.zero_()
            return model(ids[:, :prefill].contiguous(), inference_params=cache, num_last_tokens=1).logits

        def step(x, model=model, cache=cache):
            return model(x, inference_params=cache, num_last_tokens=1).logits

        stream = [token[:, None].contiguous() for token in ids[:, prefill:].T]
        prompt()
        cache.seqlen_offset = prefill
        eager = [step(x).clone() for x in stream]
        expected = snapshot(cache)
        prompt()
        cache.seqlen_offset = prefill
        buffer = stream[0].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = step(buffer)
        prompt()
        cache.seqlen_offset = prefill
        checks = []
        for x, expected_logits in zip(stream, eager):
            buffer.copy_(x)
            graph.replay()
            checks.append(fp32_distance(output, expected_logits))
        cache_checks = [fp32_distance(a, b) for pair, ref in zip(snapshot(cache), expected)
                        for a, b in zip(pair, ref)]
        if not (all(map(passes, checks)) and all(map(passes, cache_checks))):
            return {"pass": False, "graph_logits": checks, "graph_cache": cache_checks}
        plans.append((prompt, buffer, stream, graph, cache, output))

    timing = [[], []]
    for order in ((0, 1), (1, 0), (0, 1)):
        for index in order:
            prompt, buffer, stream, graph, cache, _ = plans[index]
            torch.cuda.synchronize()
            start = time.perf_counter()
            prompt()
            torch.cuda.synchronize()
            boundary = time.perf_counter()
            cache.seqlen_offset = prefill
            for x in stream:
                buffer.copy_(x)
                graph.replay()
            torch.cuda.synchronize()
            end = time.perf_counter()
            timing[index].append({"ttft_ms": 1000*(boundary-start),
                                  "request_ms": 1000*(end-start),
                                  "tpot_ms": 1000*(end-boundary)/len(stream)})
    return {"pass": True, "full": timing[0], "compact": timing[1]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "plans", "packed-source", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.packed_source))
    from phase3b0r_packed import PackedMixer

    base, source = prepare(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    full = packed_variant(base, PackedMixer)
    rng = np.random.default_rng(661578)
    vocab = base.lm_head.weight.shape[0]
    ids = torch.as_tensor(rng.integers(0, vocab, size=(16, 256)), device="cuda")
    ref = compare_values(request(full, ids[:2, :13], 8), request(base, ids[:2, :13], 8))
    emit(args.output, "full-gate", ref)
    if not ref["pass"]:
        return
    for path in sorted(args.plans.glob("*-[0-9][0-9].json")):
        if path.name.startswith("Random"):
            continue
        plan = json.loads(path.read_text())
        layouts = [Layout(h, source.head_dim, 1, source.state_dim) for h in plan["heads"]]
        orders = [Order(tuple(tuple(g) for g in row), (tuple(range(source.state_dim)),))
                  for row in plan["orders"]]
        native = build_native(base, source, layouts, orders)
        packed = packed_variant(native, PackedMixer)
        gate = compare_values(request(packed, ids[:2, :13], 8), request(native, ids[:2, :13], 8))
        row = {"gate": gate, "full_weight_bytes": packed_bytes(full),
               "candidate_weight_bytes": packed_bytes(packed), "timing": {}}
        if gate["pass"]:
            for batch in (1, 16):
                row["timing"][str(batch)] = paired_timing(full, packed, ids[:batch], 128)
        emit(args.output, path.stem, row)
        print(f"Completed {path.stem} {gate['pass']}", flush=True)
        del native, packed


if __name__ == "__main__":
    main()
