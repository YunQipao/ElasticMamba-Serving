"""Reproduce the preregistered paired State confirmation intervals."""
import argparse
import json
from pathlib import Path

import numpy as np

DOMAINS = ("color", "number", "relationship")
PRIMARY = ("Ghost112", "BASS112", "SPAR112")


def load(path):
    row = json.loads(path.read_text())
    docs = {v["id"]: v["sum_nll"] / v["tokens"] for v in row["language"]}
    memory = {v["id"]: int(v["correct"]) for v in row["memory"]}
    if len(docs) != 64 or len(memory) != 640 * 2 * 3:
        raise ValueError(f"incomplete Phase 2 evidence in {path.name}")
    return row, docs, memory


def bounds(values, alpha, seed, *, upper=False, bounded=False):
    n = len(values)
    mean = float(np.mean(values))
    if np.std(values) == 0 and bounded:
        # At most this mass can lie on an unobserved worst outcome with 1-alpha confidence.
        limit = 1 if upper else -1
        return mean, mean + (limit - mean) * (1 - alpha ** (1 / n))
    rng = np.random.default_rng(seed)
    means = np.empty(200_000)
    for start in range(0, len(means), 2_000):
        count = min(2_000, len(means) - start)
        means[start:start+count] = values[rng.integers(0, n, size=(count, n))].mean(1)
    bound = float(np.quantile(means, 1 - alpha if upper else alpha))
    return mean, bound


def paired(path, names):
    _, full_docs, full_mem = load(path / "Full.json")
    ids_by_domain = {d: sorted(k for k in full_mem if k.startswith(d + ":")) for d in DOMAINS}
    keys = [(d, [f"{d}:{i}:{dist}" for i in range(640) for dist in ("short", "long")]) for d in DOMAINS]
    if any(ids_by_domain[d] != sorted(ids) for d, ids in keys):
        raise ValueError("Full memory family keys do not match the sealed protocol")
    full = {d: np.asarray([full_mem[k] for k in ids]).reshape(640, 2) for d, ids in keys}
    competence = {}
    for i, d in enumerate(DOMAINS):
        mean, lower = bounds(full[d].mean(1), .05 / 3, 533120 + i, bounded=True)
        competence[d] = {"mean": mean, "lower": lower, "above_chance": lower > .25}
    out = {"confidence": "one-sided Bonferroni 95% over 12 primary comparisons",
           "full_nll": float(np.mean(list(full_docs.values()))), "competence": competence, "tiers": {}}
    for tier in names:
        row, docs, mem = load(path / f"{tier}.json")
        if docs.keys() != full_docs.keys() or mem.keys() != full_mem.keys():
            raise ValueError(f"cannot pair candidate {tier} against the reference")
        alpha = .05 / 12
        mean, upper = bounds(np.asarray([docs[k] - value for k, value in full_docs.items()]),
                             alpha, 530120, upper=True)
        summary = {"language_delta_nll": {"mean": mean, "upper": upper}, "memory": {},
                   "role": "confirmation" if tier in PRIMARY else "screen with nominal primary threshold",
                   "cache_and_decode_gate": None if row.get("gate") is None else row["gate"]["pass"],
                   "rotation_gate": row.get("full_rotation_gate_pass")}
        for i, (d, ids) in enumerate(keys):
            accuracy = np.asarray([mem[k] for k in ids]).reshape(640, 2)
            delta = accuracy - full[d]
            mean, lower = bounds(delta.mean(1), alpha, 530700+i, bounded=True)
            summary["memory"][d] = {"candidate": float(accuracy.mean()), "mean": mean, "lower": lower,
                "short_delta": float(delta[:, 0].mean()), "long_delta": float(delta[:, 1].mean()),
                "short_full": float(full[d][:, 0].mean()), "long_full": float(full[d][:, 1].mean())}
        summary["quality_pass"] = upper <= .1 and all(
            competence[d]["above_chance"] and summary["memory"][d]["lower"] >= -.05 for d in DOMAINS)
        out["tiers"][tier] = summary
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--tiers", nargs="+", default=PRIMARY)
    args = parser.parse_args()
    print(json.dumps(paired(args.path, args.tiers), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
