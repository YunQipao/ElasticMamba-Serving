"""Matched full-width, native, and post-convolution BASS recovery."""
import argparse
import gc
import json
import re
from pathlib import Path

import torch
from torch import nn
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_cache import cached_forward
from .phase8_native import order_for
from .phase9_eval import read_fixture
from .phase9_native import Schedule, evaluate_one, train


BC_WEIGHTS = ("w_in", "w_conv", "conv_bias")


class InteractionSchedule(Schedule):
    OMIT = {"Q": ("continuation", "reconstruction"), "R": ("qa", "continuation"),
            "J": ("continuation",)}

    def sample(self, recipe, step, grouped=False, omit=None):
        if recipe in self.OMIT:
            if grouped or omit:
                raise ValueError("interaction arms use a fixed ordinary objective")
            return super().sample("B", step, omit=self.OMIT[recipe])
        return super().sample(recipe, step, grouped=grouped, omit=omit)


def partial_bc(layer, extent):
    """Tune the same B/C coordinate rows whether the forward uses full or narrow state."""
    if extent == layer.rank:
        layer.adapt_bc()
        return
    if not 0 < extent < layer.rank:
        raise ValueError(f"invalid trainable extent {extent} for rank {layer.rank}")
    rank = layer.rank
    for name, start in zip(BC_WEIGHTS, (2 * layer.width, layer.width, layer.width)):
        original = getattr(layer, name)
        layer.adapted[name] = nn.Parameter(
            torch.cat((original[start:start + extent], original[start + rank:start + rank + extent])))

    def effective(name, start):
        base = getattr(layer, name)
        if name not in layer.adapted:
            return base
        b, c = layer.adapted[name].chunk(2)
        return torch.cat((base[:start], b, base[start + extent:start + rank],
                          c, base[start + rank + extent:]))
    layer.effective = effective


class Models:
    def __init__(self, args):
        self.weights, self.count = checkpoint(args.model, args.device)
        self.order = order_for(args.ghost, args.basis)
        if args.order is not None:
            self.order = json.loads(args.order.read_text())["order"]
        if len(self.order) != self.count or any(sorted(row) != list(range(128)) for row in self.order):
            raise ValueError("coordinate order must be a full permutation for each layer")
        self.bases = [q.to(args.device) for q in
                      torch.load(args.basis, weights_only=True, map_location="cpu")["q_dt"]]
        self.plans = json.loads(args.plans.read_text()) if args.plans else {}
        self.teacher = ReferenceMamba(self.weights, self.count)

    def cache_elements(self, ranks, basis_family):
        if len(ranks) != self.count or any(rank < 1 or rank > 128 for rank in ranks):
            raise ValueError("invalid layer ranks")
        return sum(
            (layer.width + 2 * (128 if basis_family == "bass" else rank)) * layer.w_conv.size(-1)
            + layer.width * rank
            for layer, rank in zip(self.teacher.layers, ranks)
        )

    def build(self, layout, train=False):
        if layout == "full":
            if train:
                raise ValueError("use full96/full64 to specify the trainable extent")
            return self.teacher, None
        if layout in self.plans:
            plan = self.plans[layout]
            ranks = plan["ranks"]
            expected = self.cache_elements([96] * self.count, "native")
            if self.cache_elements(ranks, plan["basis"]) != expected:
                raise ValueError("nonuniform plan must match uniform96 Conv+SSM bytes")
            if plan["basis"] == "bass":
                if train:
                    raise ValueError("frozen BASS plan")
                return self.teacher, [q[:, :rank].contiguous() for q, rank in zip(self.bases, ranks)]
            model = ReferenceMamba(self.weights, self.count, [row[:rank] for row, rank in zip(self.order, ranks)])
            if train:
                for layer in model.layers:
                    partial_bc(layer, layer.rank)
            return model, None
        match = re.fullmatch(r"(native|full|bass)([0-9]+)(?:e([0-9]+))?", layout)
        if not match:
            raise ValueError(f"unknown layout {layout}")
        family, rank, extent = match.groups()
        rank = int(rank)
        extent = int(extent or rank)
        if family == "bass":
            if not train:
                return self.teacher, [q[:, :rank].contiguous() for q in self.bases]
            model = ReferenceMamba(self.weights, self.count, self.order)
            bases = [q[row, :rank].contiguous() for q, row in zip(self.bases, self.order)]
        elif family in ("native", "full"):
            state_rank = rank if family == "native" else 128
            model = ReferenceMamba(self.weights, self.count, [row[:state_rank] for row in self.order])
            bases = None
        else:
            raise ValueError(f"unknown layout {layout}")
        if train:
            for layer in model.layers:
                partial_bc(layer, extent)
        return model, bases


@torch.inference_mode()
def initialization_gate(models, args):
    generator = torch.Generator().manual_seed(10647)
    ids = torch.randint(1009, (2, 37), generator=generator).to(args.device)
    results = {}
    for rank in (64, 96, 112):
        trainable = set()
        for variant in ("native", "bass", "full"):
            layout = f"{variant}{rank}"
            model, bases = models.build(layout, train=True)
            fixed, fixed_bases = models.build("full" if variant == "full" else layout)
            expected, caches = cached_forward(fixed, ids, bases=fixed_bases)
            actual, actual_caches = cached_forward(model, ids, bases=bases)
            torch.testing.assert_close(actual, expected, atol=.002, rtol=.0002)
            assert all(x.state.shape == y.state.shape for x, y in zip(caches, actual_caches))
            n = sum(p.numel() for p in model.parameters())
            trainable.add(n)
            for layer in model.layers:
                layer.merge_bc()
            merged, _ = cached_forward(model, ids, bases=bases)
            torch.testing.assert_close(actual, merged, atol=.002, rtol=.0002)
            results[layout] = {
                "initial_logit_max_abs": float((actual - expected).abs().max()),
                "merge_logit_max_abs": float((actual - merged).abs().max()),
                "trainable_parameters": n,
            }
            del model, fixed, bases, fixed_bases, caches, actual_caches
            gc.collect()
        if len(trainable) != 1:
            raise ValueError("different trainable parameter counts at a matched rank")
    emit(args.output / "matched-init-gate.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "fixture", "history", "output", "basis"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("ghost", "order", "plans", "benchmark"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pad", type=int, default=288)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--evaluate", nargs="*", default=[])
    parser.add_argument("--splits", nargs="+", default=["blind"])
    parser.add_argument("--open-limit", type=int, default=0)
    parser.add_argument("--old-metrics", action="store_true")
    parser.add_argument("--quac", type=Path)
    parser.add_argument("--basis-check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    fixture = read_fixture(args.fixture)
    old = read_fixture(args.history)
    args.output.mkdir(parents=True, exist_ok=True)
    models = Models(args)
    if args.basis_check:
        initialization_gate(models, args)
    for record in args.runs:
        recipe, layout, seed, steps, objective = record.split(":")
        print("train", record, flush=True)
        train(models, layout, fixture, old, tok, args, recipe, int(seed), int(steps), objective,
              sampler_cls=InteractionSchedule)
        gc.collect()
    if args.evaluate:
        benchmark = read_fixture(args.benchmark) if args.benchmark else fixture
        for record in args.evaluate:
            name, layout, path = record.split(":", 2)
            print("evaluate", name, flush=True)
            evaluate_one(name, layout, Path(path) if path else None, models, benchmark, old, tok, args)
            gc.collect()


if __name__ == "__main__":
    main()
