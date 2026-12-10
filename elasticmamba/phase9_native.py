"""Matched native/BASS B/C adaptation on source-disjoint, full-answer batches."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_cache import cached_forward
from .phase7_native import adapt, sync
from .phase7_native_language import sha256
from .phase8_data import examples, natural, synthetic
from .phase8_native import order_for, score as old_score
from .phase8_native_transfer import score as quac_score


@dataclass(frozen=True)
class Task:
    history: list
    suffix: list
    target: list
    label: str


class Schedule:
    """Pair LM RNG, answer lengths and input shapes across all four recipes."""

    def __init__(self, fixture, language, tok, seed, pad):
        self.language = language
        self.windows = [(i, start) for i, doc in enumerate(language)
                        for start in range(0, len(doc) - 129, 128)]
        self.seed = seed
        self.pad = pad
        self.lm_rng = np.random.default_rng(seed)
        self.sources = tuple(sorted(fixture["train"]))
        if "squad" not in self.sources or len(self.sources) < 2:
            raise ValueError("need SQuAD and at least one other training source")
        self.pool = defaultdict(list)
        for source, families in fixture["train"].items():
            for family in families:
                futures = family["futures"]
                if any(k not in futures for k in ("qa", "continuation", "reconstruction")):
                    continue
                self.pool[source, len(futures["qa"]["target"])].append(family)
                self.pool[source, 0].append(family)
        if any(not self.pool[s, 1] for s in self.sources):
            raise ValueError("each training source needs one-token QA")
        self.lengths = [n for n in range(2, 6) if all(self.pool[s, n] for s in self.sources)]
        if not self.lengths:
            raise ValueError("no matched multi-token QA buckets")
        self.synthetic = [next(examples(tok, family, "narrative" if i % 2 else "table"))
                          for i, family in enumerate(synthetic(tok, "train", 384))]

    @staticmethod
    def future(family, kind, length, source):
        bundle = family["futures"][kind]
        if len(bundle["target"]) < length:
            raise ValueError(f"short {kind} target in {source}")
        return Task(family["history"], bundle["suffix"], bundle["target"][:length], f"{source}:{kind}")

    def sample(self, recipe, step, grouped=False, omit=None):
        # Advance exactly the same LM sampler every step, including task slots.
        ids = [self.language[i][k:k + 129] for i, k in
               (self.windows[j] for j in self.lm_rng.integers(len(self.windows), size=4))]
        if step % 4:
            return [Task(row[:1], [], row[1:], "shared_language") for row in ids], 128
        task_step = step // 4 - 1
        rng = np.random.default_rng(self.seed + 117 + task_step)
        length = self.lengths[task_step % len(self.lengths)]
        lengths = (1, length, 4, 4)
        if recipe == "A":
            return [Task(row[:-n], [], row[-n:], "extra_language") for row, n in zip(ids, lengths)], self.pad
        sources = tuple(self.sources[(task_step + i) % len(self.sources)] for i in range(4))
        if recipe == "B":
            sources = ("squad",) * 4
        families = [pool[int(rng.integers(len(pool)))] for pool in
                    (self.pool[s, bucket] for s, bucket in zip(sources, (1, length, 0, 0)))]
        if grouped:
            sources = (sources[0], sources[1], sources[1], sources[1])
            families[2:] = [families[1], families[1]]
        tasks = [self.future(family, kind, n, s) for family, kind, n, s in
                 zip(families, ("qa", "qa", "continuation", "reconstruction"), lengths, sources)]
        if recipe == "D" and task_step % 4 < 2:
            item = self.synthetic[int(rng.integers(len(self.synthetic)))]
            tasks[0] = Task(list(item.ids), [], [item.choices[item.gold]], "synthetic:qa")
        if omit:
            omitted = (omit,) if isinstance(omit, str) else omit
            suffixes = tuple(f":{name}" for name in omitted)
            tasks = [Task(row[:-n], [], row[-n:], "extra_language") if task.label.endswith(suffixes) else task
                     for row, n, task in zip(ids, lengths, tasks)]
        return tasks, self.pad


def pack(tasks, width, device):
    inputs, positions, labels, valid = [], [], [], []
    target_width = max(len(x.target) for x in tasks)
    for item in tasks:
        prompt = item.history + item.suffix
        sequence = prompt + item.target[:-1]
        if not prompt or not item.target or len(sequence) > width:
            raise ValueError(f"batch shape {len(sequence)} > {width}, or empty target/prompt")
        n = len(item.target)
        inputs.append(sequence + [0] * (width - len(sequence)))
        start = len(prompt) - 1
        positions.append(list(range(start, start + n)) + [start] * (target_width - n))
        labels.append(item.target + [0] * (target_width - n))
        valid.append([True] * n + [False] * (target_width - n))
    return tuple(torch.tensor(v, device=device) for v in (inputs, positions, labels, valid))


def group_prediction(model, tasks, ids, pos, valid, bases):
    from .phase9_future import fork_sequence_scores

    if any(item.history != tasks[1].history for item in tasks[2:]):
        raise ValueError("future branches need the same document prefix")
    history = tasks[1].history
    prefix = torch.tensor([history[:-1]], device=ids.device)
    suffixes = [history[-1:] + item.suffix + item.target[:-1] for item in tasks[1:]]
    length = max(map(len, suffixes))
    suffix = torch.tensor([[item + [0] * (length - len(item)) for item in suffixes]], device=ids.device)
    offsets = pos[1:] - len(history) + 1
    joint = fork_sequence_scores(model, prefix, suffix, offsets[None], bases=bases, mask=valid[None, 1:])
    singleton = model(ids[:1], positions=pos[:1], bases=bases)
    return torch.cat((singleton, joint[0]), dim=0)


class Models:
    def __init__(self, directory, ghost, basis, device, protected_plan=None):
        self.weights, self.count = checkpoint(directory, device)
        self.order = order_for(ghost, basis)
        if len(self.order) != self.count:
            raise ValueError("state basis and model have different layer counts")
        raw = torch.load(basis, weights_only=True, map_location="cpu")["q_dt"]
        self.fixed_bases = [q[:, :112].contiguous().to(device) for q in raw]
        self.matched_bases = [q[rows].contiguous() for q, rows in zip(self.fixed_bases, self.order)]
        self.protected_bases = None
        if protected_plan is not None:
            ranks = json.loads(protected_plan.read_text())["SPAR112"]
            if len(ranks) != self.count or sum(ranks) != 112 * self.count:
                raise ValueError("frozen protected plan does not match model or total rank budget")
            self.protected_bases = [q[:, :rank].contiguous().to(device) for q, rank in zip(raw, ranks)]
        self.teacher = ReferenceMamba(self.weights, self.count)

    def build(self, layout, train=False):
        if layout == "full":
            return self.teacher, None
        if layout == "spar" and self.protected_bases is not None and not train:
            return self.teacher, self.protected_bases
        if layout == "bass":
            if not train:
                return self.teacher, self.fixed_bases
            model = ReferenceMamba(self.weights, self.count, self.order)
            adapt(model)
            return model, self.matched_bases
        rank = 128 if layout == "full-adapt" else int(layout.removeprefix("native"))
        model = ReferenceMamba(self.weights, self.count, [r[:rank] for r in self.order])
        if train:
            if rank >= 112:
                adapt(model)
            else:
                for layer in model.layers:
                    layer.adapt_bc()
        return model, None


def train(models, layout, fixture, old, tok, a, recipe, seed, steps, objective, *, sampler_cls=Schedule):
    if objective not in ("ordinary", "grouped", "robust", "omit-qa", "omit-continuation", "omit-reconstruction"):
        raise ValueError(f"unknown objective {objective}")
    torch.manual_seed(seed)
    model, bases = models.build(layout, train=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sampler = sampler_cls(fixture, old["language_train"], tok, seed, a.pad)
    counts = Counter()
    curve = []
    peak = 0
    teacher_s = 0.
    start = time.perf_counter()
    tag = f"{recipe}-{layout}-{seed}-{objective}"
    schedule_hash = hashlib.sha256()
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        grouped = objective in ("grouped", "robust")
        omit = objective.removeprefix("omit-") if objective.startswith("omit-") else None
        tasks, width = sampler.sample(recipe, step, grouped, omit)
        ids, pos, labels, valid = pack(tasks, width, a.device)
        for item in tasks:
            counts[item.label] += len(item.target)
            counts["actual_input_tokens"] += len(item.history) + len(item.suffix) + len(item.target) - 1
        counts["supervised"] += sum(len(item.target) for item in tasks)
        counts["padded_teacher_tokens"] += ids.numel()
        counts["teacher_forwards"] += 1
        schedule_hash.update(repr(tasks).encode())
        sync(a.device)
        tick = time.perf_counter()
        with torch.no_grad():
            teacher = models.teacher(ids, positions=pos).log_softmax(-1)
        sync(a.device)
        teacher_s += time.perf_counter() - tick
        logits = (group_prediction(model, tasks, ids, pos, valid, bases) if grouped and step % 4 == 0
                  else model(ids, positions=pos, bases=bases))
        ce = F.cross_entropy(logits[valid], labels[valid])
        kl = F.kl_div(logits.log_softmax(-1), teacher, reduction="none", log_target=True).sum(-1)
        kd = kl[valid].mean()
        if objective == "robust" and step % 4 == 0:
            # Keep the singleton QA term and its exact weight. Couple the three
            # remaining per-function means for this document without another teacher pass.
            from .phase9_future import robust_future_kd
            grouped_kl = torch.stack([kl[i][valid[i]].mean() for i in (1, 2, 3)])
            lengths = kl.new_tensor([len(x.target) for x in tasks[1:]])
            kd = (kl[0, 0] + lengths.sum() * robust_future_kd(grouped_kl[None], weights=lengths[None])) / (1 + lengths.sum())
        loss = .75 * ce + .25 * kd
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 128 == 0 or step == steps:
            curve.append([step, float(loss.detach())])
            print(tag, step, curve[-1][-1], flush=True)
        del teacher, logits, ce, kl, kd, loss
        if step in (84, 680, steps):
            if a.device == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated())
            path = a.output / f"{tag}-{step}.pt"
            if step in (680, steps):
                torch.save({k: v.detach().cpu() for k, v in model.named_parameters()}, path)
            emit(a.output / f"{tag}-{step}-training.json", {
                "recipe": recipe, "layout": layout, "objective": objective, "seed": seed, "step": step,
                "counts": dict(counts), "teacher_s": teacher_s, "wall_s": time.perf_counter() - start,
                "trainable_parameters": sum(v.numel() for v in model.parameters()), "peak_training_bytes": peak or None,
                "curve": curve, "schedule_sha256": schedule_hash.hexdigest(),
                "checkpoint_sha256": sha256(path) if path.is_file() else None,
            })


def size(tensors):
    storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(storage.values())


@torch.inference_mode()
def numerical_controls(models, args):
    generator = torch.Generator().manual_seed(94027)
    ids = torch.randint(1009, (2,37), generator=generator).to(args.device)
    checks = {}
    for fixed, adapted in (("full", "full-adapt"), ("bass", "bass")):
        left, lb = models.build(fixed)
        right, rb = models.build(adapted, train=True)
        a, lcache = cached_forward(left, ids, bases=lb)
        b, rcache = cached_forward(right, ids, bases=rb)
        torch.testing.assert_close(a, b, atol=.002, rtol=.0002)
        checks[fixed] = {"logits_max_abs": float((a-b).abs().max()),
                         "state_shapes_equal": all(l.state.shape == r.state.shape for l,r in zip(lcache,rcache)),
                         "trainable_parameters": sum(v.numel() for v in right.parameters())}
    emit(args.output / "matched-init-gate.json", checks)


@torch.inference_mode()
def evaluate_one(name, layout, saved, models, fixture, old, tok, args):
    from .phase9_eval import evaluate

    model, bases = models.build(layout, train=saved is not None)
    digest = None
    adapter_bytes = 0
    if saved:
        values = torch.load(saved, weights_only=True, map_location=args.device)
        if set(values) != set(dict(model.named_parameters())):
            raise ValueError("adapter does not match frozen layout")
        model.load_state_dict(values, strict=False)
        digest = sha256(saved)
        adapter_bytes = size(model.parameters())
        for layer in model.layers:
            layer.merge_bc()
    online_bytes = size(bases) if bases is not None else 0
    _, cache = cached_forward(model, torch.tensor([[1, 7, 14, 22]], device=args.device), bases=bases)
    resource = {"conv_bytes": size(entry.conv for entry in cache), "ssm_bytes": size(entry.state for entry in cache),
                "unique_weights_bytes": size(model.buffers()), "adapter_bytes_before_merge": adapter_bytes,
                "retained_adapter_bytes": size(model.parameters()), "online_basis_bytes": online_bytes}
    rows = evaluate(model, fixture, tok, args.device, bases=bases, splits=tuple(args.splits), open_limit=args.open_limit)
    if args.old_metrics:
        rows["historical"] = old_score(model, old, args.device, bases=bases)
    if args.quac:
        families = natural(tok, args.quac, args.quac, [], "external", 100)
        prompts = [p for f in families for p in examples(tok, f, "real", many=False)]
        rows["quac_first_token"] = quac_score(model, prompts, {f.key:f.cluster for f in families},
                                              args.device, bases=bases)
    emit(args.output / f"{name}-quality.json", {
        "name": name, "layout": layout, "checkpoint_sha256": digest, "fp32_reference_layout": resource,
        "scores": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "fixture", "history", "output", "basis"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--ghost", type=Path)
    parser.add_argument("--protected-plan", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pad", type=int, default=288)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--evaluate", nargs="*", default=[])
    parser.add_argument("--splits", nargs="+", default=["validation", "blind"])
    parser.add_argument("--open-limit", type=int, default=0)
    parser.add_argument("--old-metrics", action="store_true")
    parser.add_argument("--quac", type=Path)
    parser.add_argument("--basis-check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    fixture = json.loads(args.fixture.read_text())
    old = json.loads(args.history.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    models = Models(args.model, args.ghost, args.basis, args.device, args.protected_plan)
    if args.basis_check:
        numerical_controls(models, args)
    for row in args.runs:
        recipe, layout, seed, steps, objective = row.split(":")
        print("train", row, flush=True)
        train(models, layout, fixture, old, tok, args, recipe, int(seed), int(steps), objective)
        gc.collect()
    for row in args.evaluate:
        name, layout, path = row.split(":", 2)
        print("evaluate", name, flush=True)
        evaluate_one(name, layout, Path(path) if path else None, models, fixture, old, tok, args)
        gc.collect()


if __name__ == "__main__":
    main()
