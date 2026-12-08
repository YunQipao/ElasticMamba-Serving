"""Rank correlations and anchor overlap for the matched discovery ablations."""
import argparse
import json
from pathlib import Path

import numpy as np


def ranks(values):
    _, inverted, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverted]


def spearman(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def raw(path):
    data = json.loads(path.read_text())
    docs = {row["id"]: row["sum_nll"] / row["tokens"] for row in data["language"]}
    memory = {row["id"]: (row["nll"], int(row["correct"])) for row in data["memory"]}
    return docs, memory


def metric(docs, memory, groups, split):
    records = [value for key, value in docs.items()
               if split is None or groups[key.split(":")[0]] == split]
    retrieval = np.array([value for key, value in memory.items()
                         if split is None or (int(key.split(":")[-1]) // 8) == split])
    return np.r_[np.mean(records), retrieval.mean(0)]


def summarize(directory):
    docs, memory = raw(directory / "Full.json")
    keys = sorted({k.split(":")[0] for k in docs})
    groups = {key: i % 2 for i, key in enumerate(keys)}
    axes = {"head": [], "state": []}
    for axis in axes:
        for path in sorted(directory.glob(f"{axis}-*.json")):
            other_docs, other_memory = raw(path)
            if other_docs.keys() != docs.keys() or other_memory.keys() != memory.keys():
                raise ValueError("missing paired anchor ablation rows")
            axes[axis].append([metric(other_docs, other_memory, groups, split) -
                               metric(docs, memory, groups, split) for split in (None, 0, 1)])
    head, state = (np.array(axes[axis]) for axis in ("head", "state"))
    if len(head) != len(state) or len(head) != len(json.loads((directory / "metadata.json").read_text())["heads"]):
        raise ValueError("incomplete layer coverage in matched ablation")
    k = max(1, len(head) // 8)
    results = {"layer_count": len(head), "top_k": k, "language_book_split": groups, "metrics": {}}
    for i, key in enumerate(("language_nll", "recall_choice_nll", "recall_accuracy_loss")):
        h, s = head[:, :, i].copy(), state[:, :, i].copy()
        if i == 2:
            h, s = -h, -s
        a, b = [np.argsort(-v[:, 0], kind="stable")[:k].tolist() for v in (h, s)]
        results["metrics"][key] = {"cross_axis_spearman": spearman(h[:, 0], s[:, 0]),
            "split_cross_axis_spearman": [spearman(h[:, j], s[:, j]) for j in (1, 2)],
            "head_split_stability": spearman(h[:, 1], h[:, 2]),
            "state_split_stability": spearman(s[:, 1], s[:, 2]),
            "head_top": a, "state_top": b, "overlap": sorted(set(a) & set(b)),
            "head_mean_effect_by_layer": h[:, 0].tolist(),
            "state_mean_effect_by_layer": s[:, 0].tolist()}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps({path.name: summarize(path) for path in args.directories}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
