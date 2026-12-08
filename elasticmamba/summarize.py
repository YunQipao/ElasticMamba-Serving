"""Summaries from Phase 1 raw CUDA discovery outputs."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import median


def read(path):
    return json.loads(path.read_text())


def repeat_interval(candidate, baseline, draws=2000):
    rng = Random(60489)
    effects = []
    for _ in range(draws):
        a = median(rng.choices(candidate, k=len(candidate)))
        b = median(rng.choices(baseline, k=len(baseline)))
        effects.append(1. - a / b)
    effects.sort()
    return [effects[int(.025 * draws)], effects[int(.975 * draws)]]


def one_timing(path):
    info = read(path / "metadata.json")
    rows, hot_times = {}, {}
    for candidate in sorted(path.glob("*.json")):
        if candidate.name == "metadata.json":
            continue
        evidence = read(candidate)
        row = {"short_gate": evidence.get("gate", {}).get("pass", False)}
        if "error" in evidence:
            row["error"] = evidence["error"]
        if "benchmark" in evidence:
            perf = evidence["benchmark"]
            row.update({field: perf[field] for field in (
                "graph_pass", "weight_bytes", "cache_bytes", "cold_request_ms", "capture_ms",
                "peak_allocated_mixed_process", "peak_reserved_mixed_process",
            )})
            hot_times[evidence["tier"]] = {}
            for mode, samples in perf["timing"].items():
                if samples:
                    hot_times[evidence["tier"]][mode] = [r["request_ms"] for r in samples]
                    stats = {key: median(r[key] for r in samples) for key in ("ttft_ms", "tpot_ms", "request_ms")}
                    stats["tokens_s"] = info["batch"] * info["decode"] / (stats["request_ms"] / 1000)
                    row[mode] = stats
        rows[evidence["tier"]] = row
    for tier, row in rows.items():
        for mode in ("graph", "eager"):
            if mode in row and mode in rows.get("Native", {}):
                baseline = rows["Native"][mode]["request_ms"]
                row[mode]["relative_request_improvement"] = 1. - row[mode]["request_ms"] / baseline
                if tier != "Native":
                    row[mode]["independent_repeat_95pct"] = repeat_interval(
                        hot_times[tier][mode], hot_times["Native"][mode])
    best_full = {}
    for mode in ("graph", "eager"):
        controls = [(rows[tier][mode]["request_ms"], tier) for tier in ("Native", "ReorderedFull", "PackedFull")
                    if tier in rows and mode in rows[tier]]
        if not controls:
            continue
        reference_ms, reference = min(controls)
        best_full[mode] = reference
        for tier, row in rows.items():
            if mode not in row:
                continue
            row[mode]["improvement_to_fastest_full"] = 1. - row[mode]["request_ms"] / reference_ms
            if tier != reference:
                row[mode]["repeat_95pct_to_fastest_full"] = repeat_interval(
                    hot_times[tier][mode], hot_times[reference][mode])
    return {"metadata": info, "best_full": best_full, "candidates": rows}


def one_quality(path):
    summaries = {}
    for candidate in sorted(path.glob("*.json")):
        if candidate.name in ("metadata.json", "gate.json", "calibration-scores.json"):
            continue
        value = read(candidate)
        language = value["language"]
        memory = {}
        for r in value["memory"]:
            key = r["id"].split(":", 1)[0]
            correct, total = memory.get(key, (0, 0))
            memory[key] = (correct + int(r["correct"]), total + 1)
        summaries[candidate.stem] = {
            "nll": sum(r["sum_nll"] for r in language) / sum(r["tokens"] for r in language),
            "memory_correct_total": memory,
        }
    if "Native" in summaries:
        for value in summaries.values():
            value["delta_nll_to_native"] = value["nll"] - summaries["Native"]["nll"]
    return {"metadata": read(path / "metadata.json"), "candidates": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["timing", "quality"])
    parser.add_argument("dir", type=Path)
    args = parser.parse_args()
    extractor = one_timing if args.kind == "timing" else one_quality
    print(json.dumps(extractor(args.dir), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
