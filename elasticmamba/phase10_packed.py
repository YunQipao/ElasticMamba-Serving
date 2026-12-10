"""Checkpoint-bound FP32 comparison of Packed Full, native ranks and batched BASS projection."""
import argparse
import gc
import json
from pathlib import Path
import sys

import torch
from causal_conv1d import causal_conv1d_update
from mamba_ssm.ops.triton.selective_state_update import selective_state_update

from .cuda_packed import packed_bytes, packed_variant
from .cuda_screen import benchmark, build_native, compare_values, request
from .phase2_state import prepare
from .phase5_evaluation import emit
from .phase7_cache import cached_forward
from .phase7_native_language import sha256
from .phase10_native import Models
from .reference import Layout, Order


def projected_tier(packed_mixer):
    class ProjectedPacked(packed_mixer):
        def __init__(self, mixer, heads, keep_conv_history):
            super().__init__(mixer, heads, keep_conv_history)
            if self.groups != 1:
                raise ValueError("test covers only the one-group checkpoint layout")
            self.register_buffer("basis", mixer.phase10_basis)

        @property
        def rank(self):
            return self.basis.size(-1)

        def allocate(self, hidden):
            if self.basis is None:
                return super().allocate(hidden)
            return (
                hidden.new_zeros(hidden.size(0), self.conv_width + 2 * self.bc, self.d_conv),
                hidden.new_zeros(hidden.size(0), self.nheads, self.headdim, self.rank),
            )

        def _split_conv(self, convolved):
            if self.basis is None:
                return super()._split_conv(convolved)
            stream = convolved[..., :self.width].unflatten(-1, (self.nheads, self.headdim))
            bc = convolved[..., self.conv_width:].contiguous().view(-1, self.d_state)
            matrix = (bc @ self.basis).view(*convolved.shape[:-1], 2, self.rank)
            b, c = (lane.contiguous() for lane in matrix.split(1, dim=-2))
            return stream, b, c

        def step(self, hidden, conv, state):
            if self.basis is None:
                return super().step(hidden, conv, state)
            z, raw, dt = self._project(hidden[:, 0])
            values = causal_conv1d_update(raw, conv, self.conv_weight, self.conv_bias, self.activation)
            stream, b, c = self._split_conv(values)
            state_output = selective_state_update(
                state, stream, dt.unsqueeze(-1).expand(-1, -1, self.headdim),
                self.A[:, None, None].expand(-1, self.headdim, self.rank), b, c,
                self.D[:, None].expand(-1, self.headdim), dt_bias=self.dt_bias[:, None].expand(-1, self.headdim),
                dt_softplus=True)
            return self._readout(state_output.flatten(-2), z).unsqueeze(1)

    return ProjectedPacked


def compare_reference(candidate, reference, bases, ids, split, full_rank_native=()):
    prefill = reference(ids[:, :split], bases=bases)
    _, prefix = cached_forward(reference, ids[:, :split], bases=bases)
    carry = prefix
    suffix = []
    for token in ids[:, split:].T:
        scores, carry = cached_forward(reference, token[:, None], carry, bases=bases)
        suffix.append(scores[:, None])
    expected_caches = [tuple((item.conv, item.state) for item in edge) for edge in (prefix, carry)]
    actual = request(candidate, ids, split)
    actual_caches = [tuple((conv[..., -expected[0].size(-1):], state @ bases[i] if i in full_rank_native else state)
                           for i, ((conv, state), expected) in enumerate(zip(edge, expected_edge)))
                     for edge, expected_edge in zip(actual[2:], expected_caches)]
    return compare_values((*actual[:2], *actual_caches), (prefill, torch.cat(suffix, 1), *expected_caches))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "quality", "packed-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("ghost", "order", "plans", "adapter"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--layout", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--prefill", type=int, default=128)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--seed", type=int, default=10451)
    parser.add_argument("--keep-full-rank-native", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    sys.path.insert(0, str(args.packed_source))
    from phase3b0r_packed import PackedMixer

    digest = sha256(args.adapter) if args.adapter else None
    quality = json.loads(args.quality.read_text())
    if quality["checkpoint_sha256"] != digest or quality["layout"] != args.layout:
        raise ValueError("quality and timing must use the same layout and checkpoint")
    models = Models(args)
    reference, bases = models.build(args.layout, train=bool(args.adapter))
    if args.adapter:
        values = torch.load(args.adapter, weights_only=True, map_location="cuda")
        if set(values) != set(dict(reference.named_parameters())):
            raise ValueError("adapter keys differ from the reference layout")
        reference.load_state_dict(values, strict=False)
        for layer in reference.layers:
            layer.merge_bc()
        del values

    base, source = prepare(args.model)
    ranks = [layer.rank for layer in reference.layers]
    shapes = [Layout(source.heads, source.head_dim, source.groups, rank) for rank in ranks]
    order = Order((tuple(range(source.heads)),), (tuple(range(source.state_dim)),))
    physical = base if all(rank == source.state_dim for rank in ranks) else build_native(
        base, source, shapes, [order] * len(shapes))
    full_rank_native = set()
    for i, (target, layer) in enumerate(zip(physical.backbone.layers, reference.layers)):
        target.mixer.in_proj.weight.copy_(layer.w_in)
        target.mixer.conv1d.weight.copy_(layer.w_conv)
        target.mixer.conv1d.bias.copy_(layer.conv_bias)
        if bases is not None:
            q = bases[i]
            if args.keep_full_rank_native and q.shape[0] == q.shape[1]:
                identity = torch.eye(q.size(0), device=q.device)
                torch.testing.assert_close(q.T @ q, identity, atol=2e-5, rtol=2e-5)
                full_rank_native.add(i)
                q = None
            target.mixer.register_buffer("phase10_basis", q)

    packed = packed_variant(physical, PackedMixer if bases is None else projected_tier(PackedMixer))
    rng = torch.Generator().manual_seed(args.seed)
    sample = torch.randint(1009, (2, 37), generator=rng).cuda()
    gates = []
    for length, split in ((17, 12), (37, 29)):
        ids = sample[:, :length]
        packed_gate = compare_reference(packed, reference, bases, ids, split, full_rank_native)
        native_control = compare_values(request(packed, ids, split), request(physical, ids, split)) if bases is None else None
        gates.append({"length": length, "split": split, "reference": packed_gate, "native_control": native_control})
    passed = all(g["reference"]["pass"] and (g["native_control"] is None or g["native_control"]["pass"])
                 for g in gates)
    state_rank = [r if bases is None else q.size(-1) for r, q in zip(ranks, bases or [None] * len(ranks))]
    cache = packed.allocate_inference_cache(args.batch, args.prefill + args.decode)
    storage = packed_bytes(packed)
    row = {
        "precision": "FP32", "checkpoint_sha256": digest, "quality_sha256": sha256(args.quality),
        "layout": args.layout, "ranks": state_rank, "gates": gates, "passed": passed,
        "weight_and_packed_buffer_bytes": storage, "batch": args.batch, "prefill": args.prefill, "decode": args.decode,
        "basis_bytes": sum(q.nbytes for i, q in enumerate(bases) if i not in full_rank_native) if bases is not None else 0,
        "full_rank_native_layers": sorted(full_rank_native),
        "adapter_bytes_before_merge": quality["fp32_reference_layout"]["adapter_bytes_before_merge"],
        "retained_adapter_bytes": 0,
        "conv_bytes": sum(pair[0].nbytes for pair in cache.values()),
        "ssm_bytes": sum(pair[1].nbytes for pair in cache.values()),
    }
    emit(args.output, row)
    if passed:
        del models, reference, base, physical, cache, bases
        gc.collect()
        torch.cuda.empty_cache()
        tokens = torch.randint(packed.config.vocab_size, (args.batch, args.prefill + args.decode), generator=rng).cuda()
        timing = benchmark(packed, tokens, args.prefill, 3)
        for trials in timing["timing"].values():
            for trial in trials:
                trial["decode_tokens_per_s"] = args.batch * 1000 / trial["tpot_ms"]
                trial["all_tokens_per_s"] = args.batch * (args.prefill + args.decode) * 1000 / trial["request_ms"]
        row["benchmark"] = timing
        emit(args.output, row)


if __name__ == "__main__":
    main()
