"""Phase12 checkpoint-bound executor: inherited arithmetic with explicit first-request stages."""
from time import perf_counter
MODULE_ENTERED = perf_counter()
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import sys

import torch
from causal_conv1d import causal_conv1d_update
from mamba_ssm.ops.triton.selective_state_update import selective_state_update

from .cuda_packed import packed_bytes, packed_variant
from .checkpoint_gate import fp32_distance, passes
from .cuda_screen import benchmark, build_native, cache_for, compare_values, request
from .phase2_state import prepare
from .phase5_evaluation import emit
from .phase7_cache import cached_forward
from .phase7_native_language import sha256
from .phase10_native import Models
from .phase9_eval import read_fixture, token_probabilities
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


def quality_probe(candidate, quality, fixture, device):
    data = read_fixture(fixture)['eval']['blind']
    expected = {row['id']: row for row in quality['scores']['scores']['blind']}
    if set(expected) != {row['id'] for row in data}:
        raise ValueError('quality probe uses a different confirmation bank')
    sources = defaultdict(list)
    for row in data:
        sources[row['source']].append(row)
    selected = [row for _, rows in sorted(sources.items()) for row in
                sorted(rows, key=lambda r: hashlib.sha256(('phase11-binding:'+r['id']).encode()).hexdigest())[:4]]
    jobs = [(row['histories']['correct']+row['suffix'], answer) for row in selected for answer in row['choices']]
    class PositionedPhysical:
        def __call__(self, ids, positions, bases=None):
            cache = cache_for(candidate, len(ids), ids.shape[-1])
            logits = candidate(ids.contiguous(), inference_params=cache, num_last_tokens=0).logits
            index = torch.arange(len(ids), device=ids.device)
            return logits[index, positions] if positions.ndim == 1 else logits[index[:, None], positions]

    probabilities = token_probabilities(PositionedPhysical(), jobs, device, batch=8)
    actual = torch.tensor([sum(values)/len(values) for values in probabilities]).reshape(len(selected), 4)
    target = torch.tensor([expected[row['id']]['scores']['correct']['mean_logp'] for row in selected])
    distance = fp32_distance(actual, target)
    return {'documents': len(selected), 'fixture_sha256': sha256(fixture),
            'gate': {'distance': distance, 'pass': passes(distance)},
            'scope': 'deployed physical prefill numeric consistency with stored full-answer log probabilities; no model or endpoint selection'}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "basis", "quality", "packed-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("ghost", "order", "plans", "adapter"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument('--quality-fixture', type=Path)
    parser.add_argument("--layout", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--prefill", type=int, default=128)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--seed", type=int, default=10451)
    parser.add_argument("--keep-full-rank-native", action="store_true")
    parser.add_argument("--native-execution", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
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

    if args.native_execution and bases is not None:
        raise ValueError("native execution control requires an unrotated physical model")
    packed = physical if args.native_execution else packed_variant(physical, PackedMixer if bases is None else projected_tier(PackedMixer))
    model_ready_s = perf_counter() - MODULE_ENTERED
    # One real eager request before any validation Prefill; no diagnostic cache snapshots.
    cold_ids = torch.randint(1009, (args.batch, args.prefill + args.decode),
                             generator=torch.Generator().manual_seed(args.seed)).cuda()
    cold_cache = cache_for(packed, args.batch, cold_ids.shape[1])
    torch.cuda.synchronize()
    cold_started = perf_counter()
    cold_prefill = packed(cold_ids[:, :args.prefill].contiguous(), inference_params=cold_cache,
                          num_last_tokens=1).logits
    cold_cache.seqlen_offset = args.prefill
    cold_last = cold_prefill
    for cold_token in cold_ids[:, args.prefill:].T:
        cold_last = packed(cold_token[:, None].contiguous(), inference_params=cold_cache,
                           num_last_tokens=1).logits
    torch.cuda.synchronize()
    first_eager_ms = 1000 * (perf_counter() - cold_started)
    cold_finite = bool(torch.isfinite(cold_prefill).all() and torch.isfinite(cold_last).all())
    cold_peak = torch.cuda.max_memory_allocated()
    del cold_ids, cold_cache, cold_prefill, cold_last, cold_token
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
    probe = quality_probe(packed, quality, args.quality_fixture, args.device) if args.quality_fixture else None
    passed = passed and cold_finite and (probe is None or probe['gate']['pass'])
    state_rank = [r if bases is None else q.size(-1) for r, q in zip(ranks, bases or [None] * len(ranks))]
    cache = packed.allocate_inference_cache(args.batch, args.prefill + args.decode)
    storage = (sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in (*packed.parameters(), *packed.buffers())}.values())
               if args.native_execution else packed_bytes(packed))
    row = {
        "cold_process_stages": {"module_entry_to_model_ready_s": model_ready_s,
                                "first_eager_request_before_validation_ms": first_eager_ms,
                                "first_request_finite": cold_finite,
                                "first_request_peak_allocated_bytes": cold_peak,
                                "compiler_disk_cache_isolated": False,
                                "scope": "first request in fresh process before numerical Prefill checks; shared persistent compiler caches, validation/parent models still resident; not minimal standalone cold deployment"},
        "precision": "FP32", "checkpoint_sha256": digest, "quality_sha256": sha256(args.quality),
        "layout": args.layout, "native_execution": args.native_execution, "ranks": state_rank, "gates": gates, "passed": passed,
        'quality_probe': probe,
        'input_fingerprints': {key: sha256(path) for key, path in {
            'pretrained_weights': args.model/'pytorch_model.bin', 'config': args.model/'config.json',
            'basis': args.basis, 'order': args.order, 'ghost': args.ghost, 'plans': args.plans,
            'executor': Path(__file__),
            'packed_source': args.packed_source/'phase3b0r_packed.py'}.items() if path is not None},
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
        # Release the validation loop's last reference layer and test input.
        # The candidate owns its deployed tensors independently.
        del layer, target, sample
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
