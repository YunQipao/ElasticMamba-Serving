"""CUDA correctness and timing screen for static native-kernel Mamba2 tiers."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
from torch import nn
from torch.nn import functional as F

from .checkpoint_gate import fp32_distance, from_checkpoint, passes
from .inherited.scan_precision import enable
from .language import LanguageModel
from .reference import Layout, Order, Tier, build


def shape_and_order(layers, args, vocab):
    source = Layout(layers[0].mixer.nheads, layers[0].mixer.headdim, 1, layers[0].mixer.d_state)
    rng = np.random.default_rng(args.seed)
    orders = [Order((tuple(rng.permutation(source.heads)),), (tuple(rng.permutation(source.state_dim)),))
              for _ in layers]
    tokens = torch.from_numpy(rng.integers(0, vocab, size=(args.batch, args.prefill + args.decode)))
    return source, orders, tokens


class AlignedProjection(nn.Linear):
    """Keep the logical projection width, and pad only its output storage stride."""

    def forward(self, x):
        value = F.linear(x, self.weight, self.bias)
        width = value.size(-1)
        return F.pad(value, (0, -width % 8))[..., :width]


class PaddedWeightProjection(nn.Linear):
    """Reserve alignment rows in the weight and return a view of valid outputs."""

    def __init__(self, inputs, outputs, weight):
        padding = -outputs % 8
        super().__init__(inputs, outputs + padding, bias=False, device="meta")
        self.logical_outputs = outputs
        self.weight = nn.Parameter(F.pad(weight, (0, 0, 0, padding)))

    def forward(self, x):
        return super().forward(x)[..., :self.logical_outputs]


def build_native(base, source, target, orders, *, aligned_weights=False):
    model = copy.deepcopy(base)
    shapes = [target] * len(model.backbone.layers) if isinstance(target, Layout) else target
    if len(shapes) != len(model.backbone.layers):
        raise ValueError("every layer needs a shape")
    for block, order, target in zip(model.backbone.layers, orders, shapes):
        m = block.mixer
        head, coord = [torch.as_tensor(idx, device="cuda") for idx in order.indices(source, target)]
        channel = (head[:, None] * source.head_dim + torch.arange(source.head_dim, device="cuda")).flatten()
        w, n = source.width, source.state_dim
        rows = torch.cat((channel, w + channel, 2*w + coord, 2*w + n + coord, 2*w + 2*n + head))
        conv = torch.cat((channel, w + coord, w + n + coord))
        in_weight = nn.Parameter(m.in_proj.weight[rows].contiguous())
        if len(rows) % 8 and aligned_weights:
            m.in_proj = PaddedWeightProjection(m.in_proj.in_features, len(rows), in_weight)
        else:
            if len(rows) % 8:
                m.in_proj = AlignedProjection(m.in_proj.in_features, len(rows), bias=False, device="meta")
            m.in_proj.weight = in_weight
            m.in_proj.out_features = len(rows)
        m.conv1d.weight = nn.Parameter(m.conv1d.weight[conv].contiguous())
        m.conv1d.bias = nn.Parameter(m.conv1d.bias[conv].contiguous())
        m.conv1d.in_channels = m.conv1d.out_channels = m.conv1d.groups = len(conv)
        m.out_proj.weight = nn.Parameter(m.out_proj.weight[:, channel].contiguous())
        m.out_proj.in_features = len(channel)
        m.norm.weight = nn.Parameter(m.norm.weight[channel].contiguous())
        m.norm.group_size = target.width
        for key in ("A_log", "D", "dt_bias"):
            setattr(m, key, nn.Parameter(getattr(m, key)[head].contiguous()))
        m.d_ssm = m.d_inner = target.width
        m.nheads, m.d_state = target.heads, target.state_dim
    return model


def cache_for(model, batch, length):
    return InferenceParams(max_seqlen=length, max_batch_size=batch,
                           key_value_memory_dict=model.allocate_inference_cache(batch, length, dtype=torch.float32))


def snapshot(cache):
    return tuple(tuple(v.detach().clone() for v in pair) for pair in cache.key_value_memory_dict.values())


def request(model, tokens, split):
    cache = cache_for(model, len(tokens), tokens.shape[1])
    a = model(tokens[:, :split], inference_params=cache).logits
    prefix = snapshot(cache)
    cache.seqlen_offset = split
    b = [model(t[:, None].contiguous(), inference_params=cache).logits for t in tokens[:, split:].T]
    return a, torch.cat(b, dim=1), prefix, snapshot(cache)


def permute_cache(raw, source, target, orders):
    for (conv, ssm), order in zip(raw, orders):
        head, coord = order.indices(source, target)
        ch = (head[:, None] * source.head_dim + np.arange(source.head_dim)).ravel()
        channels = np.r_[ch, source.width + coord, source.width + source.state_dim + coord]
        yield conv[:, channels], ssm[:, head][..., coord]


def logits_metrics(a, b):
    distance = fp32_distance(a, b)
    a_log, b_log = a.double().log_softmax(-1), b.double().log_softmax(-1)
    distance["kl_reference_to_candidate"] = ((b_log - a_log) * b_log.exp()).sum(-1).mean().item()
    distance["top1_agreement"] = (a.argmax(-1) == b.argmax(-1)).double().mean().item()
    return distance


def compare_values(gpu, expected):
    a, b, prefix, final = gpu
    result = {"prefill": logits_metrics(a.cpu(), expected[0].cpu()),
              "decode": logits_metrics(b.cpu(), expected[1].cpu())}
    for name, measured, reference in (("prefix", prefix, expected[2]), ("final", final, expected[3])):
        result[name] = [{"conv": fp32_distance(conv.cpu(), rc.cpu()),
                         "ssm": fp32_distance(state.cpu(), rs.cpu())}
                        for (conv, state), (rc, rs) in zip(measured, reference)]
    result["pass"] = all(passes(result[key]) for key in ("prefill", "decode")) and all(
        passes(v) for edge in ("prefix", "final") for row in result[edge] for v in row.values())
    return result


def expected_cpu(checkpoint, config, source, target, orders, ids, split):
    loaded, weights, prenorm, embed, final = checkpoint
    if loaded != source:
        raise ValueError("CPU and CUDA architectures differ")
    model = LanguageModel(tuple(Tier(target, build(w, source, target, order)) for w, order in zip(weights, orders)),
                          tuple(prenorm), embed, final)
    session = model.start(len(ids))
    prefill = session.prefill(ids[:, :split])
    prefix = tuple((torch.from_numpy(l.cache.conv.copy()), torch.from_numpy(l.cache.ssm.copy())) for l in session.layers)
    decode = torch.stack([session.decode(t) for t in ids[:, split:].T], dim=1)
    end = tuple((torch.from_numpy(l.cache.conv), torch.from_numpy(l.cache.ssm)) for l in session.layers)
    return prefill, decode, prefix, end


def benchmark(model, all_ids, split, repetitions):
    batch, length = all_ids.shape
    tokens = all_ids[:, :split].contiguous()
    decode_ids = [row[:, None].contiguous() for row in all_ids[:, split:].T]
    cache = cache_for(model, batch, length)

    def prefill():
        cache.seqlen_offset = 0
        for pair in cache.key_value_memory_dict.values():
            for tensor in pair:
                tensor.zero_()
        return model(tokens, inference_params=cache, num_last_tokens=1).logits

    def step(ids):
        return model(ids, inference_params=cache, num_last_tokens=1).logits

    def run_steps(fn):
        last = None
        cache.seqlen_offset = split
        for ids in decode_ids:
            last = fn(ids)
        return last

    def synchronize():
        torch.cuda.synchronize()
        return time.perf_counter()

    t0 = synchronize()
    prefill()
    run_steps(step)
    cold_ms = (synchronize() - t0) * 1000
    prefill()
    cache.seqlen_offset = split
    eager_logits = [step(ids).clone() for ids in decode_ids]
    eager_cache = snapshot(cache)
    prefill()
    static = decode_ids[0].clone()
    cache.seqlen_offset = split
    graph = torch.cuda.CUDAGraph()
    graph_before = {k: v for k, v in torch.cuda.memory_stats().items() if k.endswith("bytes.all.current")}
    t0 = synchronize()
    with torch.cuda.graph(graph):
        static_out = step(static)
    capture_ms = (synchronize() - t0) * 1000
    graph_delta = {k: v - graph_before[k] for k, v in torch.cuda.memory_stats().items() if k in graph_before}

    def replay(ids):
        static.copy_(ids)
        graph.replay()
        return static_out

    prefill()
    cache.seqlen_offset = split
    step_metrics = [fp32_distance(replay(ids), output) for ids, output in zip(decode_ids, eager_logits)]
    graph_cache = snapshot(cache)
    gate = {"step_logits": step_metrics,
            "cache": [fp32_distance(a, b) for gp, ep in zip(graph_cache, eager_cache) for a, b in zip(gp, ep)]}
    passed = all(map(passes, step_metrics)) and all(map(passes, gate["cache"]))
    del eager_logits, eager_cache, graph_cache
    measurements = {"eager": [], "graph": []}
    preparation_peak_allocated = torch.cuda.max_memory_allocated()
    preparation_peak_reserved = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    for repeat in range(repetitions):
        modes = [("eager", step), ("graph", replay)] if repeat % 2 == 0 else [("graph", replay), ("eager", step)]
        for label, fn in modes:
            if label == "graph" and not passed:
                continue
            start = synchronize()
            prefill()
            boundary = synchronize()
            run_steps(fn)
            end = synchronize()
            measurements[label].append({"ttft_ms": 1000*(boundary-start),
                                        "tpot_ms": 1000*(end-boundary)/(length-split),
                                        "request_ms": 1000*(end-start)})
    sizes = {p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in model.parameters()}
    cache_size = sum(t.nbytes for pair in cache.key_value_memory_dict.values() for t in pair)
    return {"cold_request_ms": cold_ms, "capture_ms": capture_ms, "graph_gate": gate,
            "graph_capture_allocator_delta_bytes": graph_delta,
            "graph_pass": passed, "timing": measurements, "weight_bytes": sum(sizes.values()),
            "cache_bytes": cache_size, "peak_allocated_mixed_process": torch.cuda.max_memory_allocated(),
            "peak_reserved_mixed_process": torch.cuda.max_memory_reserved(),
            "process_lifetime_peak_allocated_bytes": max(preparation_peak_allocated, torch.cuda.max_memory_allocated()),
            "process_lifetime_peak_reserved_bytes": max(preparation_peak_reserved, torch.cuda.max_memory_reserved()),
            "peak_scope": "lifetime includes initialization, reference verification and capture; legacy mixed_process fields cover timed inference phase"}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prefill", type=int, default=128)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--native-gate-only", action="store_true")
    ap.add_argument("--shared", action="store_true")
    ap.add_argument("--aligned-weights", action="store_true")
    ap.add_argument("--ghost-mappings", type=Path)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enable()
    cfg = json.loads((args.model / "config.json").read_text())
    checkpoint = from_checkpoint(args.model / "pytorch_model.bin", cfg)
    base = MambaLMHeadModel.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    source, orders, ids = shape_and_order(base.backbone.layers, args, cfg["vocab_size"])
    if args.ghost_mappings:
        from .cuda_state_quality import ordered_coordinates
        ghost = ordered_coordinates(json.loads(args.ghost_mappings.read_text()), source.state_dim)
        if len(ghost) != len(orders):
            raise ValueError("GHOST2 mappings do not cover every layer of the checkpoint")
        orders = [Order((tuple(range(source.heads)),), (coordinates,)) for coordinates in ghost]
    ids_cuda = ids.cuda()
    gate_ids = ids[:2, :13].contiguous()
    print("Checking native short request", flush=True)
    native = request(base, gate_ids.cuda(), 8)
    rows = []
    shared_full = None
    resident = []
    if args.shared and args.aligned_weights:
        ap.error("shared segments and padded weight are independent execution paths")
    if args.shared:
        from .cuda_shared import build_shared, unique_weight_bytes
        shared_full = build_native(base, source, source, orders)
    candidates = (("Native", source.heads, 128), ("ReorderedFull", source.heads, 128),
                  ("Compute90", round(source.heads*.9), 128), ("Compute83", round(source.heads*.83), 128),
                  ("Compute75", round(source.heads*.75), 128), ("Memory87", source.heads, 112),
                  ("Memory75", source.heads, 96), ("Balanced", round(source.heads*.9), 112))
    args.output.mkdir(parents=True, exist_ok=False)
    import mamba_ssm, triton, causal_conv1d
    metadata = {"model": args.model.name, "batch": args.batch, "prefill": args.prefill, "decode": args.decode,
                "seed": args.seed, "repetitions": args.reps, "aligned_weights": args.aligned_weights, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "mamba_ssm": mamba_ssm.__version__, "triton": triton.__version__,
                "causal_conv1d": causal_conv1d.__version__, "gpu": torch.cuda.get_device_name(),
                "weights_sha256": hash_file(args.model / "pytorch_model.bin"),
                "ghost_mappings_sha256": hash_file(args.ghost_mappings) if args.ghost_mappings else None}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    for name, heads, dim in candidates:
        if args.only and name not in args.only:
            continue
        print(f"Starting {name}", flush=True)
        result = {"tier": name, "heads": heads, "state_dim": dim}
        model = None
        try:
            shape = Layout(heads, source.head_dim, 1, dim)
            if name == "Native":
                model = base
            elif shared_full is None or name == "ReorderedFull":
                model = build_native(base, source, shape, orders, aligned_weights=args.aligned_weights)
            else:
                model = build_shared(shared_full, source, shape)
                result["engine"] = "shared_prefix"
                standalone = build_native(base, source, shape, orders)
                result["unique_weight_bytes_native_plus_hot"] = unique_weight_bytes(base, standalone)
                result["unique_weight_bytes_full_plus_shared"] = unique_weight_bytes(shared_full, model)
                result["unique_weight_bytes_all_shared"] = unique_weight_bytes(shared_full, *resident, model)
                resident.append(model)
                del standalone
            if name == "Native":
                canonical = [Order((tuple(range(source.heads)),), (tuple(range(source.state_dim)),))
                             for _ in orders]
                expected = expected_cpu(checkpoint, cfg, source, shape, canonical, gate_ids, 8)
                observed = native
            elif name == "ReorderedFull":
                expected = (native[0], native[1], tuple(permute_cache(native[2], source, shape, orders)),
                            tuple(permute_cache(native[3], source, shape, orders)))
                observed = request(model, gate_ids.cuda(), 8)
            else:
                expected = expected_cpu(checkpoint, cfg, source, shape, orders, gate_ids, 8)
                observed = request(model, gate_ids.cuda(), 8)
            result["gate"] = compare_values(observed, expected)
            del expected, observed
            if result["gate"]["pass"] and not args.native_gate_only:
                result["benchmark"] = benchmark(model, ids_cuda, args.prefill, args.reps)
        except (RuntimeError, ValueError, AssertionError) as exc:
            result["error"] = {"type": type(exc).__name__, "message": str(exc).splitlines()[0]}
        finally:
            if model is not base:
                del model
            torch.cuda.empty_cache()
        rows.append(result)
        (args.output / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(f"Finished {name}, pass={result.get('gate', {}).get('pass')}", flush=True)


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
