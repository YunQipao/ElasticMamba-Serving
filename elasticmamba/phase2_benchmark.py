"""Independent-process formal benchmark and cache ledgers for confirmed State tiers."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .checkpoint_gate import fp32_distance, passes
from .cuda_screen import benchmark, cache_for, compare_values, hash_file, logits_metrics, request, snapshot
from .phase2_compact import build_compact
from .phase2_state import emit, prepare


def state_gate(model, ids, split):
    prefill, decode, _, after = request(model, ids, split)
    direct = cache_for(model, len(ids), ids.shape[1])
    combined = model(ids, inference_params=direct).logits
    no_cache = model(ids).logits
    logits = {"prefill": logits_metrics(prefill, combined[:, :split]),
              "decode": logits_metrics(decode, combined[:, split:]),
              "empty_cache": logits_metrics(combined, no_cache)}
    state = [{"conv": fp32_distance(a, r), "ssm": fp32_distance(b, s)}
             for (a, b), (r, s) in zip(after, snapshot(direct))]
    return {"logits": logits, "state": state,
            "pass": all(map(passes, logits.values())) and
                    all(passes(x) for row in state for x in row.values())}


def cache_ledger(model, batch, budget_mib):
    budget = budget_mib * 1024 ** 2
    probe = cache_for(model, 1, 2048)
    aliases = set()
    sizes = [0, 0]
    for pair in probe.key_value_memory_dict.values():
        for j, tensor in enumerate(pair):
            storage = tensor.untyped_storage()
            assert storage.data_ptr() not in aliases
            aliases.add(storage.data_ptr())
            sizes[j] += storage.nbytes()
    del probe
    count = budget // sum(sizes)
    baseline = torch.cuda.memory_allocated()
    pool = [cache_for(model, 1, 2048) for _ in range(count)]
    for session in pool:
        for conv, state in session.key_value_memory_dict.values():
            conv.zero_()
            state.zero_()
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() - baseline
    if allocated > budget:
        raise ValueError("actual persistent allocator usage exceeds the cache-only budget")
    seed_tokens = torch.arange(32, device="cuda")[None]
    next_token = seed_tokens[:, :1].contiguous()
    torch.cuda.synchronize()
    online_start = torch.cuda.Event(enable_timing=True)
    online_end = torch.cuda.Event(enable_timing=True)
    online_start.record()
    for session in pool:
        model(seed_tokens, inference_params=session, num_last_tokens=1)
        session.seqlen_offset = seed_tokens.shape[1]
    for _ in range(3):
        for session in pool:
            model(next_token, inference_params=session, num_last_tokens=1)
            session.seqlen_offset += 1
    online_end.record()
    online_end.synchronize()
    live_replay_ms = online_start.elapsed_time(online_end)
    del pool[1:]
    # Measure save/restore of a request's recurrent tensors without changing its tier.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    template = pool[0]
    # A fixed-batch request with the same pool cap independently verifies the shape.
    batched = cache_for(model, count, 2048)
    model(seed_tokens.expand(count, -1).contiguous(), inference_params=batched, num_last_tokens=1)
    batched.seqlen_offset = seed_tokens.shape[1]
    value = model(next_token.expand(count, -1).contiguous(), inference_params=batched, num_last_tokens=1)
    if not torch.isfinite(value.logits).all():
        raise ValueError("maximum cache-budget batch produced nonfinite logits")
    del batched
    target = cache_for(model, 1, 2048)
    start.record()
    for _ in range(10):
        for i, pair in template.key_value_memory_dict.items():
            for dst, src in zip(target.key_value_memory_dict[i], pair):
                dst.copy_(src)
    end.record()
    end.synchronize()
    return {"pool_budget_bytes": budget, "sessions_allocated_and_touched": count,
            "per_session_conv_bytes": sizes[0], "per_session_ssm_bytes": sizes[1],
            "pool_allocator_live_bytes": allocated, "batch": batch,
            "max_batch_under_same_cache_cap_verified": count, "live_session_forward_device_ms": live_replay_ms,
            "live_session_prefill": 32, "live_session_decode_steps": 3,
            "same_tier_copy_ms": start.elapsed_time(end) / 10}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--basis", type=Path, required=True)
    p.add_argument("--quality", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tier", choices=("Full", "PackedFull", "BASS112", "SPAR112"), required=True)
    p.add_argument("--packed-source", type=Path)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--prefill", type=int, required=True)
    p.add_argument("--decode", type=int, required=True)
    p.add_argument("--round", type=int, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    quality = json.loads(args.quality.read_text())
    summary = json.loads(args.summary.read_text())
    compact = args.tier in ("BASS112", "SPAR112")
    if compact and not summary["tiers"][args.tier]["quality_pass"]:
        raise ValueError("formal timing requires a passing sealed quality result")
    meta = json.loads((args.quality.parent / "metadata.json").read_text())
    weights = hash_file(args.model / "pytorch_model.bin")
    basis_sha = hash_file(args.basis)
    if weights != meta["weights"] or basis_sha != meta["mapping"]["basis"]:
        raise ValueError("runtime weights or basis do not match the confirmed model")
    model, _ = prepare(args.model)
    native = None
    if args.tier == "PackedFull":
        sys.path.insert(0, str(args.packed_source))
        from phase3b0r_packed import PackedMixer
        from .cuda_packed import packed_variant

        native = model
        model = packed_variant(native, PackedMixer)
    if compact:
        checkpoint = torch.load(args.basis, map_location="cpu", weights_only=True)
        model = build_compact(model, checkpoint["q_dt"], quality["ranks"])
    torch.cuda.empty_cache()
    vocab = model.lm_head.weight.shape[0]
    rng = np.random.default_rng(531012 + args.round)
    ids = torch.as_tensor(rng.integers(0, vocab, (args.batch, args.prefill+args.decode)), device="cuda")
    probe = ids[:4, :min(args.prefill + 8, 136)]
    split = min(args.prefill, 128)
    if native is not None:
        gate = compare_values(request(model, probe, split), request(native, probe, split))
        del native
    else:
        gate = state_gate(model, probe, split)
    sizes = {}
    for tensor in list(model.parameters()) + list(model.buffers()):
        st = tensor.untyped_storage()
        sizes[st.data_ptr()] = st.nbytes()
    basis_bytes = sum(layer.mixer.basis.nbytes for layer in model.backbone.layers) if compact else 0
    row = {"tier": args.tier, "round": args.round, "weights_sha256": weights, "basis_sha256": basis_sha,
           "quality_sha256": hash_file(args.quality), "batch": args.batch, "prefill": args.prefill,
           "decode": args.decode, "basis_bytes": basis_bytes, "unique_resident_model_bytes": sum(sizes.values()),
           "correctness": gate}
    name = f"{args.tier}-b{args.batch}-p{args.prefill}-d{args.decode}-r{args.round}"
    emit(args.output, name, row)
    if gate["pass"]:
        torch.cuda.empty_cache()
        row["process_peak_before_timing_allocated_bytes"] = torch.cuda.max_memory_allocated()
        row["process_peak_before_timing_reserved_bytes"] = torch.cuda.max_memory_reserved()
        row["timing"] = benchmark(model, ids, args.prefill, 3)
        emit(args.output, name, row)
        if args.batch == 1 and args.round == 1:
            row["cache_capacity"] = cache_ledger(model, args.batch, 256)
        emit(args.output, name, row)


if __name__ == "__main__":
    main()
