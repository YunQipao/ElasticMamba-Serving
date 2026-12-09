"""Measure comparable reference FP32 inference costs for frozen Phase 9 controls."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

import torch

from .checkpoint_gate import fp32_distance, passes
from .phase5_evaluation import emit
from .phase7_cache import cached_forward
from .phase7_native_language import sha256
from .phase9_native import Models, size


LAYOUTS = {"full", "native112", "bass", "full-adapt"}


@dataclass(frozen=True)
class Control:
    name: str
    layout: str
    adapter: Path | None


def parse_control(spec):
    fields = spec.split(":", 2)
    if len(fields) != 3:
        raise argparse.ArgumentTypeError("expected name:layout:checkpoint, with '-' for a frozen base")
    name, layout, checkpoint = fields
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or layout not in LAYOUTS or not checkpoint:
        raise argparse.ArgumentTypeError(f"invalid control name, layout, or checkpoint in {spec!r}")
    adapter = None if checkpoint == "-" else Path(checkpoint)
    if layout == "full" and adapter is not None:
        raise argparse.ArgumentTypeError("use full-adapt for adapted Full")
    if layout == "full-adapt" and adapter is None:
        raise argparse.ArgumentTypeError("full-adapt requires its frozen checkpoint")
    return Control(name, layout, adapter)


def synchronized_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    return perf_counter()


def tokens_for(batch, length, vocab, seed, device):
    rng = torch.Generator().manual_seed(seed)
    return torch.randint(vocab, (batch, length), generator=rng).to(device)


def trace(model, prefill, suffix, bases):
    first, prefix = cached_forward(model, prefill, bases=bases)
    steps = [first]
    cache = prefix
    for token in suffix:
        logits, cache = cached_forward(model, token, cache, bases=bases)
        steps.append(logits)
    return torch.stack(steps, dim=1), prefix, cache


def cache_distance(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("unexpected number of reference cache layers")
    result = {}
    for lane in ("conv", "state"):
        rows = [distance(getattr(a, lane), getattr(b, lane)) for a, b in zip(actual, expected)]
        result[lane] = {
            "max_abs": max(row["max_abs"] for row in rows),
            "max_relative_l2": max(row["relative_l2"] for row in rows),
            "pass": all(row["pass"] for row in rows),
        }
    return result


def distance(actual, expected):
    if actual.device.type == "mps":
        actual, expected = actual.cpu(), expected.cpu()
    result = fp32_distance(actual, expected)
    return {**result, "pass": passes(result)}


def merge_gate(model, bases, device, seed):
    ids = tokens_for(2, 17, min(1009, len(model.embedding)), seed, device)
    prefill, suffix = ids[:, :12].contiguous(), ids[:, 12:].split(1, dim=1)
    initial, prefix, final = trace(model, prefill, suffix, bases)
    for layer in model.layers:
        layer.merge_bc()
    merged, merged_prefix, merged_final = trace(model, prefill, suffix, bases)
    logits = distance(merged, initial)
    caches = {"prefill": cache_distance(merged_prefix, prefix), "decode": cache_distance(merged_final, final)}
    return {"logits": logits, "caches": caches, "pass": logits["pass"] and all(
        lane["pass"] for boundary in caches.values() for lane in boundary.values()
    )}


def comparable(model, bases, ids, split):
    prefill = ids[:, :split].contiguous()
    suffix = ids[:, split:].split(1, dim=1)
    incremental, _, final = trace(model, prefill, suffix, bases)
    positions = torch.arange(split - 1, ids.shape[1], device=ids.device).expand(ids.shape[0], -1)
    reference = model(ids, positions=positions, bases=bases)
    whole, whole_cache = cached_forward(model, ids, bases=bases)
    prefill_check = distance(incremental[:, 0], reference[:, 0])
    decode_check = distance(incremental[:, 1:], reference[:, 1:])
    last_check = distance(incremental[:, -1], whole)
    caches = cache_distance(final, whole_cache)
    return {"prefill": prefill_check, "decode": decode_check, "final_logit": last_check, "cache": caches,
            "pass": prefill_check["pass"] and decode_check["pass"] and last_check["pass"]
            and all(lane["pass"] for lane in caches.values())}


def prepare(args, control, device):
    models = Models(args.model, args.ghost, args.basis, str(device))
    model, bases = models.build(control.layout, train=control.adapter is not None)
    digest = None
    adapter_file_bytes = 0
    adapter_tensor_bytes = 0
    check = None
    if control.adapter is not None:
        digest = sha256(control.adapter)
        adapter_file_bytes = control.adapter.stat().st_size
        if args.quality_dir is not None:
            record = json.loads((args.quality_dir / f"{control.adapter.stem}-quality.json").read_text())
            if record["checkpoint_sha256"] != digest or record["layout"] != control.layout:
                raise ValueError(f"{control.name} checkpoint SHA256 or layout differs from Phase 9 quality record")
        weights = torch.load(control.adapter, weights_only=True, map_location="cpu")
        if set(weights) != set(dict(model.named_parameters())):
            raise ValueError(f"{control.name} checkpoint has incompatible B/C parameter keys")
        model.load_state_dict(weights, strict=False)
        adapter_tensor_bytes = size(model.parameters())
        check = merge_gate(model, bases, device, args.seed)
    residual = size(model.parameters())
    if residual:
        raise ValueError(f"{control.name} retains trainable parameters after the measured merge")
    return model, bases, {
        "layout": control.layout, "checkpoint_sha256": digest,
        "quality_sha256_verified": control.adapter is not None and args.quality_dir is not None,
        "merge_gate": check, "merged_weight_bytes": size(model.buffers()),
        "adapter_file_bytes": adapter_file_bytes, "adapter_tensor_bytes_before_merge": adapter_tensor_bytes,
        "retained_adapter_bytes": residual, "online_basis_bytes": size(bases) if bases is not None else 0,
    }


def run_request(model, prefill, suffix, bases, device):
    start = synchronized_time(device)
    _, cache = cached_forward(model, prefill, bases=bases)
    boundary = synchronized_time(device)
    for token in suffix:
        _, cache = cached_forward(model, token, cache, bases=bases)
    end = synchronized_time(device)
    return {"prefill_ms": (boundary - start) * 1000, "decode_ms": (end - boundary) * 1000,
            "request_ms": (end - start) * 1000, "decode_ms_per_step": (end - boundary) * 1000 / len(suffix)}


def cuda_baseline(device):
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return {"allocated": torch.cuda.memory_allocated(device), "reserved": torch.cuda.memory_reserved(device)}


def measure(model, bases, ids, args, device):
    result = {"numerical_gate": comparable(model, bases, ids, args.prefill)}
    if not result["numerical_gate"]["pass"]:
        return result
    prefill = ids[:, :args.prefill].contiguous()
    suffix = tuple(x.contiguous() for x in ids[:, args.prefill:].split(1, dim=1))
    logits, cache = cached_forward(model, prefill, bases=bases)
    result.update({"conv_cache_bytes": size(entry.conv for entry in cache),
                   "ssm_cache_bytes": size(entry.state for entry in cache),
                   "physical_ranks": [entry.state.shape[-1] for entry in cache]})
    result["cache_bytes"] = result["conv_cache_bytes"] + result["ssm_cache_bytes"]
    del logits, cache
    for _ in range(args.warmup):
        run_request(model, prefill, suffix, bases, device)
    baseline = cuda_baseline(device)
    trials = [run_request(model, prefill, suffix, bases, device) for _ in range(args.repeats)]
    latencies = {key: median(trial[key] for trial in trials) for key in trials[0]}
    actual_decode_tokens = len(prefill) * len(suffix)
    allocator = None
    if baseline is not None:
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        allocator = {"resident_allocated_bytes": baseline["allocated"], "resident_reserved_bytes": baseline["reserved"],
                     "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
                     "peak_additional_allocated_bytes_including_live_cache": peak_allocated - baseline["allocated"]}
    return {**result, "latency_median": latencies, "trials": trials,
            "decode_tokens_per_second": 1000 * actual_decode_tokens / latencies["decode_ms"],
            "request_decode_tokens_per_second": 1000 * actual_decode_tokens / latencies["request_ms"],
            "allocator": allocator, "isolated_workspace_bytes": None}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ghost", type=Path)
    parser.add_argument("--quality-dir", type=Path,
                        help="verify each adapted arm against <checkpoint stem>-quality.json")
    parser.add_argument("--control", type=parse_control, nargs="+", action="extend", required=True,
                        metavar="NAME:LAYOUT:CHECKPOINT")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batches", nargs="+", type=int, default=[1])
    parser.add_argument("--prefill", type=int, default=128)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=94091)
    args = parser.parse_args()
    if min(*args.batches, args.prefill, args.decode, args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error("batch and length values must be positive, and warmup count must be nonnegative")
    if len(set(args.batches)) != len(args.batches) or len({c.name for c in args.control}) != len(args.control):
        parser.error("batch sizes and control names must be unique")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = {"scope": "eager cached FP32 reference only, teacher-forced token steps",
              "cache_scope": "K-1 preceding Conv activations and actual recurrent state",
              "workspace_scope": "allocator extra includes caches and intermediates, isolated workspace unmeasured",
              "device_type": device.type, "prefill_tokens": args.prefill, "decode_tokens": args.decode,
              "warmups": args.warmup, "repetitions": args.repeats, "seed": args.seed,
              "base_weights_sha256": sha256(args.model / "pytorch_model.bin"),
              "base_config_sha256": sha256(args.model / "config.json"),
              "basis_sha256": sha256(args.basis), "coordinate_sha256": sha256(args.ghost) if args.ghost else None,
              "controls": {}}
    failed = False
    for control in args.control:
        model, bases, row = prepare(args, control, device)
        row["batches"] = {}
        if row["merge_gate"] is None or row["merge_gate"]["pass"]:
            for batch in args.batches:
                ids = tokens_for(batch, args.prefill + args.decode, len(model.embedding), args.seed, device)
                measurement = measure(model, bases, ids, args, device)
                row["batches"][str(batch)] = measurement
                failed |= not measurement["numerical_gate"]["pass"]
        else:
            failed = True
        result["controls"][control.name] = row
        del model, bases
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        emit(args.output, result)
    if failed:
        raise SystemExit("At least one FP32 gate failed. Its timing was omitted.")


if __name__ == "__main__":
    main()
