"""Weight-sharing and hot-tier accounting for fixed, already confirmed State tiers."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch

from .cuda_screen import cache_for, compare_values, hash_file, request
from .phase2_compact import build_compact
from .phase2_state import emit, prepare


def storage(models):
    unique = {}
    for model in models:
        for tensor in (*model.parameters(), *model.buffers()):
            entry = tensor.untyped_storage()
            unique[entry.data_ptr()] = entry.nbytes()
    return sum(unique.values())


def execute(model, tokens):
    cache = cache_for(model, len(tokens), tokens.shape[1])
    model(tokens[:, :64], inference_params=cache, num_last_tokens=1)
    cache.seqlen_offset = 64
    for item in tokens[:, 64:].T:
        model(item[:, None].contiguous(), inference_params=cache, num_last_tokens=1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "quality", "summary", "packed-source", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--mode", choices=("independent", "shared", "hot-full"), required=True)
    args = p.parse_args()
    meta = json.loads((args.quality / "metadata.json").read_text())
    if hash_file(args.model / "pytorch_model.bin") != meta["weights"] or hash_file(args.basis) != meta["mapping"]["basis"]:
        raise ValueError("shared experiment inputs do not match quality validation")
    summary = json.loads(args.summary.read_text())
    names = [name for name in ("BASS112", "SPAR112") if summary["tiers"][name]["quality_pass"]]
    if not names:
        raise ValueError("shared pilot requires an accepted compact tier")
    args.output.mkdir(parents=True, exist_ok=True)
    model, _ = prepare(args.model)
    bases = torch.load(args.basis, map_location="cpu", weights_only=True)["q_dt"]
    ranks = [json.loads((args.quality / f"{name}.json").read_text())["ranks"] for name in names]
    torch.cuda.synchronize()
    start = time.perf_counter()
    if args.mode == "hot-full":
        sys.path.insert(0, str(args.packed_source))
        from phase3b0r_packed import PackedMixer
        from .cuda_packed import packed_variant
        full = packed_variant(model, PackedMixer)
    else:
        full = copy.deepcopy(model) if args.mode == "independent" else model
    tiers = [full] + [build_compact(model, bases, layout, share_weights=args.mode != "independent")
                     for layout in ranks]
    torch.cuda.synchronize()
    setup_ms = 1000 * (time.perf_counter() - start)
    ids = torch.arange(96, device="cuda")[None]
    expected = [model] + [build_compact(model, bases, layout) for layout in ranks]
    gates = [compare_values(request(m, ids[:, :13], 8), request(r, ids[:, :13], 8))
             for m, r in zip(tiers, expected)]
    del expected, model
    torch.cuda.empty_cache()
    row = {"mode": args.mode, "route_names": ["Full"] + names, "setup_additional_ms": setup_ms,
           "unique_weight_and_basis_bytes": storage(tiers), "gates": gates,
           "scope": "request dispatch with empty cache, eager device execution with host launch"}
    if all(gate["pass"] for gate in gates):
        for tier in tiers:
            execute(tier, ids)
        timings = {name: [] for name in row["route_names"]}
        dispatch_us = []
        for order in ((0, 1, 2), (2, 1, 0), (1, 0, 2)):
            for i in order:
                if i >= len(tiers):
                    continue
                torch.cuda.synchronize()
                start = time.perf_counter()
                tier = tiers[i]
                dispatch_us.append(1.e6 * (time.perf_counter() - start))
                execute(tier, ids)
                torch.cuda.synchronize()
                timings[row["route_names"][i]].append(1000 * (time.perf_counter() - start))
        row.update({"eager_request_ms": timings, "hot_host_select_median_us": median(dispatch_us)})
    emit(args.output, args.mode, row)


if __name__ == "__main__":
    main()
