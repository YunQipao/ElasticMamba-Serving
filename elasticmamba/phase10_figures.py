"""Render Phase 10 paper figures from the numeric summary (requires matplotlib)."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def quality(arm):
    return 100 * mean(domain["correct"]["rank_correct"]["mean"] for domain in arm["qa"].values())


def lambada(arm):
    correct, count = arm["lambada"]
    return 100 * correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())["370"]
    arms = data["quality"]["arms"]
    packed = data["packed"]
    colors = {"Native": "#1565a0", "Rotated BASS": "#b24832", "Full128": "#495363"}
    ranks = (64, 96, 112, 128)
    fixed = [f"fixed-native{r}" for r in ranks[:-1]] + ["fixed-full"]
    recovered = {
        "Native": ["B-native64-10101-ordinary-680", "B-native96-10101-ordinary-680",
                   "B-native112-10207-ordinary-680"],
        "Rotated BASS": ["B-bass64-10101-ordinary-680", "B-bass96-10101-ordinary-680",
                         "B-bass112-10207-ordinary-680"],
        "Full128": ["B-full96-10101-ordinary-680"],
    }

    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), layout="constrained")
    for axis, evaluator, label, limits in zip(
        axes[:2], (quality, lambada), ("Complete-answer ranking (%)", "LAMBADA accuracy (%)"),
        ((42, 77), (20, 63)),
    ):
        axis.plot(ranks, [evaluator(arms[name]) for name in fixed], color="#67768a",
                  marker="s", linestyle="--", label="Unadapted native / Full")
        for name, checkpoints in recovered.items():
            x = ranks[:-1] if len(checkpoints) == 3 else ranks[-1:]
            axis.plot(x, [evaluator(arms[key]) for key in checkpoints], marker="o",
                      color=colors[name], label=f"{name}, ~262k")
        axis.set(xlabel="Physical state rank per layer", ylabel=label, xticks=ranks, ylim=limits)
        axis.grid(axis="y", alpha=.25)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)

    axis = axes[2]
    batches = (1, 16, 32)
    for name, layout in (("Native", "native96"), ("Rotated BASS", "bass96"), ("Full128", "full96")):
        rows = [packed[f"B-{layout}-10101-ordinary-2732:batch{batch}"] for batch in batches]
        times = [[r["graph"]["request_ms"] for r in logs if r["passed"] and r["graph_pass"]] for logs in rows]
        medians = [median(group) for group in times]
        errors = [[med - min(group) for med, group in zip(medians, times)],
                  [max(group) - med for med, group in zip(medians, times)]]
        axis.errorbar(range(len(batches)), medians, yerr=errors, marker="o", color=colors[name],
                      capsize=3, label=name)
    axis.set(xlabel="Batch", ylabel="Graph request (ms)", xticks=range(len(batches)), xticklabels=batches)
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", alpha=.25)
    figure.suptitle("Mamba2-370M: recovery by function and matched-checkpoint request cost")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=185)


if __name__ == "__main__":
    main()
