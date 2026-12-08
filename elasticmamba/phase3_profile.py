"""Profile and gate frozen physical State layouts on native CUDA."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .cuda_packed import PackedLayer, packed_variant
from .cuda_screen import benchmark, build_native, cache_for, compare_values, hash_file, request
from .cuda_state_quality import ordered_coordinates
from .phase2_benchmark import state_gate
from .phase2_compact import build_compact
from .phase2_state import emit, prepare
from .phase3_runtime import build_joint
from .reference import Layout, Order


def model_for(base, layout, basis, plans, ghost, packed_source, tier):
    if tier == "Full":
        return base
    if tier == "PackedFull":
        sys.path.insert(0, str(packed_source))
        from phase3b0r_packed import PackedMixer
        return packed_variant(base, PackedMixer)
    if tier.startswith("Ghost"):
        digits = int(tier.removeprefix("Ghost"))
        coord = ordered_coordinates(json.loads(ghost.read_text()), layout.state_dim)
        orders = [Order((tuple(range(layout.heads)),), (row,)) for row in coord]
        return build_native(base, layout, Layout(layout.heads, layout.head_dim, layout.groups, digits), orders)
    rank = plans["SPAR112"] if tier.startswith("SPAR") else [128 if tier == "Rotated128" else 112] * len(basis)
    if tier == "SPAR112Native128":
        sys.path.insert(0, str(packed_source))
        from phase3b0r_packed import PackedMixer
        model = build_joint(base, basis, rank)
        for layer, q, width in zip(model.backbone.layers, basis, rank):
            if width == layout.state_dim:
                identity = torch.eye(width, dtype=q.dtype)
                if not torch.allclose(q.T @ q, identity, atol=1e-5, rtol=1e-5):
                    raise ValueError("full-rank basis is not orthogonal")
                layer.mixer = PackedLayer(layer.mixer.mixer, PackedMixer)
        return model
    if tier.endswith("Joint"):
        return build_joint(base, basis, rank)
    return build_compact(base, basis, rank, share_weights=True)


def timed_sections(model, ids, prefill):
    cache = cache_for(model, len(ids), ids.shape[1])
    inp = ids[:, :prefill].contiguous()
    dec = ids[:, prefill:prefill+1].contiguous()

    def section(input_ids, offset):
        cache.seqlen_offset = offset
        model(input_ids, inference_params=cache, num_last_tokens=1)

    section(inp, 0)
    section(dec, prefill)
    torch.cuda.synchronize()
    rows = {}
    for label, tokens, offset in (("prefill", inp, 0), ("decode", dec, prefill)):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(8):
            section(tokens, offset)
        end.record()
        end.synchronize()
        row = {"gpu_ms": start.elapsed_time(end) / 8}
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA],
                                        record_shapes=True) as trace:
                section(tokens, offset)
                torch.cuda.synchronize()
            entries = trace.key_averages(group_by_input_shape=True)
            rows_for_time = []
            for event in entries:
                device = float(event.self_device_time_total)
                name = event.key
                if device or name in ("aten::mm", "aten::matmul", "aten::copy_", "cudaLaunchKernel"):
                    rows_for_time.append({"name": name[:170], "calls": event.count,
                                          "input_shapes": str(event.input_shapes),
                                          "self_gpu_us": device, "self_cpu_us": event.self_cpu_time_total})
            row["operators"] = sorted(rows_for_time, key=lambda e: -e["self_gpu_us"])
        except (RuntimeError, AttributeError) as exc:
            row["profile_error_type"] = type(exc).__name__
        rows[label] = row
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "basis", "plans", "packed-source", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--ghost", type=Path)
    p.add_argument("--tiers", nargs="+", required=True)
    p.add_argument("--batches", nargs="+", type=int, default=[1])
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base, layout = prepare(args.model)
    basis = torch.load(args.basis, weights_only=True, map_location="cpu")["q_dt"]
    plans = json.loads(args.plans.read_text())
    emit(args.output, "metadata", {"model": args.model.name, "model_sha256": hash_file(args.model/"pytorch_model.bin"),
         "basis_sha256": hash_file(args.basis), "plans_sha256": hash_file(args.plans),
         "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)})
    rng = np.random.default_rng(731882)
    ids = torch.as_tensor(rng.integers(0, int(base.config.vocab_size), (max(15,max(args.batches)), 256)), device="cuda")
    sample = ids[:1, :17]
    for tier in args.tiers:
        try:
            model = model_for(base, layout, basis, plans, args.ghost, args.packed_source, tier)
            row = {"tier": tier}
            if tier == "PackedFull":
                gate = compare_values(request(model, sample, 12), request(base, sample, 12))
            elif tier == "SPAR112Native128":
                reference = model_for(base, layout, basis, plans, args.ghost, args.packed_source, "SPAR112")
                a, b, prefix, end = request(model, sample, 12)
                transformed = [tuple((conv, state @ q.cuda() if width == layout.state_dim else state)
                                     for (conv, state), q, width in zip(edge,basis,plans["SPAR112"]))
                               for edge in (prefix,end)]
                gate = compare_values((a,b,*transformed), request(reference,sample,12))
                del reference
            elif tier.endswith("Joint"):
                reference = model_for(base, layout, basis, plans, args.ghost, args.packed_source,
                                      tier.removesuffix("Joint"))
                gate = compare_values(request(model, sample, 12), request(reference, sample, 12))
                del reference
            elif tier == "Rotated128":
                pre, dec, begin, end = request(base, sample, 12)
                rotated = [tuple((conv, state @ q.cuda()) for (conv, state), q in zip(edge, basis))
                           for edge in (begin, end)]
                gate = compare_values(request(model, sample, 12), (pre, dec, *rotated))
            else:
                gate = state_gate(model, sample, 12)
            row["gate"] = gate
            unique = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
                      for x in (*model.parameters(), *model.buffers())}
            row["resident_bytes"] = sum(unique.values())
            emit(args.output, tier, row)
            if gate["pass"]:
                if args.profile:
                    row["profile"] = timed_sections(model, ids[:1], 128)
                row["batches"] = {}
                for batch in args.batches:
                    row["batches"][str(batch)] = benchmark(model, ids[:batch], 128, 3)
                    emit(args.output, tier, row)
        except (RuntimeError, ValueError, AssertionError, AttributeError) as exc:
            emit(args.output, f"{tier}-error", {"type": type(exc).__name__,
                                                 "message": str(exc).splitlines()[0]})
        print(tier, flush=True)


if __name__ == "__main__":
    main()
