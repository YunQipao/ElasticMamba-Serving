"""Verify native and Packed execution with the exact Phase 7 recovery checkpoint."""
import argparse
import sys
from pathlib import Path

import torch

from .cuda_packed import packed_bytes, packed_variant
from .cuda_screen import benchmark, build_native, compare_values, request
from .phase2_state import prepare
from .phase5_evaluation import emit
from .phase7_cache import cached_forward
from .phase7_native_language import restore, sha256
from .reference import Layout, Order


def compare_reference(native, reference, ids, split):
    prefill = reference(ids[:, :split])
    _, prefix = cached_forward(reference, ids[:, :split])
    before = prefix
    suffix = []
    for ids_t in ids[:, split:].T:
        scores, before = cached_forward(reference, ids_t[:, None], before)
        suffix.append(scores[:, None])
    expected_caches = [tuple((l.conv, l.state) for l in edge) for edge in (prefix, before)]
    output = request(native, ids, split)
    actual_caches = [tuple((conv[..., -r[0].size(-1):], state) for (conv, state), r in zip(a, b))
                     for a, b in zip(output[2:], expected_caches)]
    return compare_values((*output[:2], *actual_caches), (prefill, torch.cat(suffix, 1), *expected_caches))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "training", "packed-source", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--ghost", type=Path)
    source.add_argument("--bass-order", type=Path)
    p.add_argument("--method", required=True)
    p.add_argument("--batch", type=int)
    p.add_argument("--seed", type=int, default=72889)
    p.add_argument("--tier", choices=("full", "student"))
    args = p.parse_args()
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.packed_source))
    from phase3b0r_packed import PackedMixer
    base, layout = prepare(args.model)
    narrow_shape = Layout(layout.heads, layout.head_dim, layout.groups, 112)
    identity = Order((tuple(range(layout.heads)),), (tuple(range(128)),))
    _, ref, source = next(restore(args.model, args.ghost, args.bass_order, args.training,
                                  "cuda", selected={args.method}))
    narrow = build_native(base, layout, narrow_shape, [identity] * len(ref.layers))
    for left, right in zip(narrow.backbone.layers, ref.layers):
        left.mixer.in_proj.weight.copy_(right.w_in)
        left.mixer.conv1d.weight.copy_(right.w_conv)
        left.mixer.conv1d.bias.copy_(right.conv_bias)
    rng = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(1009, (2, 37), generator=rng).cuda()
    base_row = {"checkpoint_sha256": sha256(source), "precision": "FP32"}
    if args.tier is None:
        packed = packed_variant(narrow, PackedMixer)
        full = packed_variant(base, PackedMixer)
        for length, split in ((17, 12), (37, 29)):
            sample = ids[:, :length]
            row = {**base_row, "split": split, "length": length,
                   "native_vs_reference": compare_reference(narrow, ref, sample, split),
                   "packed_student_vs_native_student": compare_values(request(packed, sample, split),
                                                                        request(narrow, sample, split)),
                   "packed_full_vs_native_full": compare_values(request(full, sample, split),
                                                                 request(base, sample, split))}
            emit(args.output / f"gate-{length}.json", row)
    else:
        if args.batch is None:
            p.error("--batch is needed when timing")
        packed = packed_variant(base if args.tier == "full" else narrow, PackedMixer)
        del narrow, base, ref
        torch.cuda.empty_cache()
        tokens = torch.randint(packed.config.vocab_size, (args.batch, 256), generator=rng).cuda()
        check = benchmark(packed, tokens, 128, 3)
        check["weight_bytes"] = packed_bytes(packed)
        emit(args.output / "timing.json", {**base_row, "tier": args.tier, "batch": args.batch, "result": check})


if __name__ == "__main__":
    main()
