"""Charge each verified decode Graph by the allocator segments that it owns."""
import argparse
import json
import sys
from pathlib import Path

import torch

from .cuda_packed import packed_variant
from .cuda_screen import cache_for, hash_file
from .phase2_compact import build_compact
from .phase2_state import emit, prepare


def charge(model, batch, prefill, decode):
    ids = torch.arange(prefill + 1, device="cuda")
    prompt = ids[:prefill][None].expand(batch, -1).contiguous()
    token = ids[prefill:][None].expand(batch, -1).contiguous()
    cache = cache_for(model, batch, prefill + decode)
    model(prompt, inference_params=cache, num_last_tokens=1)
    cache.seqlen_offset = prefill
    model(token, inference_params=cache, num_last_tokens=1)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = model(token, inference_params=cache, num_last_tokens=1).logits
    graph.replay()
    torch.cuda.synchronize()
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite Graph output in allocator probe")
    pool = tuple(graph.pool())
    owned = [segment for segment in torch.cuda.memory_snapshot()
             if tuple(segment.get("segment_pool_id", ())) == pool]
    if not owned:
        raise ValueError("PyTorch snapshot did not expose any segments for the captured Graph")
    return {"batch": batch, "prefill": prefill, "decode": decode, "segment_count": len(owned),
            "graph_pool_reserved_bytes": sum(segment["total_size"] for segment in owned),
            "graph_pool_live_allocated_bytes": sum(segment["allocated_size"] for segment in owned)}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "basis", "quality", "summary", "packed-source", "output"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    args = p.parse_args()
    ref = json.loads((args.quality / "metadata.json").read_text())
    if hash_file(args.model / "pytorch_model.bin") != ref["weights"] or hash_file(args.basis) != ref["mapping"]["basis"]:
        raise ValueError("Graph ledger requires the exact weights and basis used for quality")
    sys.path.insert(0, str(args.packed_source))
    from phase3b0r_packed import PackedMixer

    base, _ = prepare(args.model)
    basis = torch.load(args.basis, map_location="cpu", weights_only=True)["q_dt"]
    summary = json.loads(args.summary.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    for tier in ("Full", "PackedFull", "BASS112", "SPAR112"):
        if tier == "Full":
            model = base
        elif tier == "PackedFull":
            model = packed_variant(base, PackedMixer)
        else:
            if not summary["tiers"][tier]["quality_pass"]:
                continue
            rank = json.loads((args.quality / f"{tier}.json").read_text())["ranks"]
            model = build_compact(base, basis, rank, share_weights=True)
        for batch, prefill, decode in ((1, 128, 128), (16, 256, 64), (32, 1024, 128)):
            try:
                row = charge(model, batch, prefill, decode)
            except (ValueError, RuntimeError) as exc:
                row = {"error_type": type(exc).__name__, "message": str(exc).splitlines()[0]}
            emit(args.output, f"{tier}-b{batch}", row)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
