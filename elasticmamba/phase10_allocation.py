"""Freeze equal-byte layer allocations and a sequential GHOST2 score adaptation."""
import argparse
import heapq
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .phase5_evaluation import emit
from .phase5_reference import Layer, ReferenceMamba
from .phase9_data import digest, file_digest
from .phase9_eval import read_fixture, token_probabilities
from .phase10_native import Models


def native_probe(models, cases, device):
    baseline = ReferenceMamba(models.weights, models.count, [row[:96] for row in models.order])
    reference = token_probabilities(baseline, cases, device)
    deltas = []
    for i, order in enumerate(models.order):
        kept = baseline.layers[i]
        baseline.layers[i] = Layer(models.weights, f"backbone.layers.{i}.", order[:64])
        shrunk = token_probabilities(baseline, cases, device)
        baseline.layers[i] = kept
        deltas.append(float(np.mean([np.mean(a) - np.mean(b) for a, b in zip(reference, shrunk)])))
    return deltas


def protected_binary(scores, count):
    indices = sorted(range(count), key=lambda i: (-scores[i], i))[:count // 2]
    selected = set(indices)
    return [128 if i in selected else 64 for i in range(count)]


def spectral_ranks(spectra, total, floor=64):
    # Equal cost per additional state mode on these one-group checkpoints.
    ranks = [floor] * len(spectra)
    heap = [(-float(spectrum[floor]), i) for i, spectrum in enumerate(spectra)]
    heapq.heapify(heap)
    for _ in range(total - sum(ranks)):
        _, i = heapq.heappop(heap)
        ranks[i] += 1
        if ranks[i] < len(spectra[i]):
            heapq.heappush(heap, (-float(spectra[i][ranks[i]]), i))
    return ranks


def ghost_per_rank(models, examples, rank, device):
    """GHOST2 H=1 joint score per word. Propagate each physically kept layer forward."""
    batch = 8
    hidden = [models.teacher.embedding[torch.tensor(examples[i:i + batch], device=device)]
              for i in range(0, len(examples), batch)]
    order, score_log = [], []
    for index, old in enumerate(models.teacher.layers):
        score = old.a.new_zeros(old.rank, dtype=torch.float64)

        def observe(trace):
            state = trace.x.new_zeros(len(trace.x), old.heads, old.head_dim, old.rank)
            for x, b, c, decay in zip(*(v.transpose(0, 1) for v in
                                      (trace.x, trace.b, trace.c, trace.log_a))):
                state = state * decay.exp()[..., None, None] + x[..., None] * b[:, None, None, :]
                score.add_((state * c[:, None, None, :]).square().sum((0, 1, 2), dtype=torch.float64))

        for x in hidden:
            old(x, observe=observe)
        positions = score.argsort(descending=True, stable=True).tolist()
        # Author's physical slicing preserves original coordinate order within the keep set.
        rows = sorted(positions[:rank]) + sorted(positions[rank:])
        order.append(rows)
        score_log.append(score.tolist())
        narrow = Layer(models.weights, f"backbone.layers.{index}.", rows[:rank])
        hidden = [x + narrow(x) for x in hidden]
    return order, score_log


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "basis", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("ghost", "order", "plans"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fixture = read_fixture(args.fixture)
    models = Models(args)
    if models.count % 2:
        raise ValueError("equal 64/128 native allocation needs an even number of layers")
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = fixture["eval"]["validation"]
    probe = []
    windows = []
    for domain in sorted({x["source"] for x in catalog}):
        subset = sorted((x for x in catalog if x["source"] == domain),
                        key=lambda x: digest("p10-alloc-probe\n" + x["id"]))
        for x in subset[:16]:
            probe.append((x["histories"]["correct"] + x["suffix"], x["choices"][x["gold"]]))
        windows.extend(x["histories"]["correct"][:128] for x in subset if len(x["histories"]["correct"]) >= 128)
    if len(windows) < 60:
        raise ValueError("need 60 read-only source-validation windows for GHOST2")
    windows = windows[:60]
    delta = native_probe(models, probe, args.device)
    protection = protected_binary(delta, models.count)
    random_order = np.random.default_rng(106081).permutation(models.count)
    random_ranks = protected_binary(random_order, models.count)
    target = models.cache_elements([96] * models.count, "native")
    rotated_conv = models.cache_elements([1] * models.count, "bass") - sum(l.width for l in models.teacher.layers)
    width = models.teacher.layers[0].width
    if any(l.width != width for l in models.teacher.layers) or (target - rotated_conv) % width:
        raise ValueError("this exact matched-byte plan needs identical physical mode widths")
    budget = (target - rotated_conv) // width
    spectra = torch.load(args.basis, weights_only=True, map_location="cpu")["singular_values_dt"]
    plans = {
        "protected": {"basis": "native", "ranks": protection},
        "reversed": {"basis": "native", "ranks": [192 - rank for rank in protection]},
        "random": {"basis": "native", "ranks": random_ranks},
        "spar": {"basis": "bass", "ranks": spectral_ranks(spectra, budget)},
    }
    for plan in plans.values():
        if models.cache_elements(plan["ranks"], plan["basis"]) != target:
            raise ValueError("Conv+SSM bytes are not exactly matched")
    emit(args.output / "plans.json", plans)
    emit(args.output / "calibration-receipt.json", {
        "matched_fp32_conv_plus_ssm_bytes": 4 * target, "calibration_fixture_sha256": file_digest(args.fixture),
        "native_probe": "QA teacher-forced answer NLL difference, all other layers fixed native96",
        "probe_documents": len(probe), "validation_sources": sorted({x["source"] for x in catalog}),
        "nll_increase_single_layer_64": delta, "ghost_windows": len(windows), "ghost_tokens": 128 * len(windows),
        "spectral_floor": 64, "spectral_total_rank": budget,
    })
    for rank in (96, 64):
        order, scores = ghost_per_rank(models, windows, rank, args.device)
        emit(args.output / f"ghost2-{rank}.json", {
            "rank": rank, "order": order, "scores": scores,
            "scope": "one-group mechanism adaptation of released GHOST2 H=1. Phase 9 development corpus, FP32",
        })


if __name__ == "__main__":
    main()
