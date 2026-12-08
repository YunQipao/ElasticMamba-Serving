"""Summarize the Head discovery matrix and select at most one recovery candidate."""
import argparse
import json
from pathlib import Path
from statistics import median


def quality(row):
    nll = sum(item["sum_nll"] for item in row["language"]) / sum(item["tokens"] for item in row["language"])
    accuracy = {}
    for domain in ("color", "number", "relationship"):
        domain_rows = [item["correct"] for item in row["memory"] if item["id"].startswith(domain + ":")]
        accuracy[domain] = sum(domain_rows) / len(domain_rows)
    return nll, accuracy


def summarize(plans, timing):
    full = json.loads((plans / "Native.json").read_text())
    full_nll, full_acc = quality(full)
    output = {"full": {"nll": full_nll, "memory": full_acc}, "candidates": {}}
    seq = {}
    for path in sorted(plans.glob("*-[0-9][0-9].json")):
        plan = json.loads(path.read_text())
        nll, memory = quality(plan)
        method, width = path.stem.rsplit("-", 1)
        width = int(width)
        if sum(plan["heads"]) != len(plan["heads"]) * width:
            raise ValueError(f"head budget mismatch in {path.name}")
        seq.setdefault(method, []).append((width, plan["heads"], plan["orders"]))
        row = {"delta_nll": nll - full_nll, "memory": memory, "timing": {},
               "accepted_screen": False}
        result = timing / path.name
        if result.exists():
            profile = json.loads(result.read_text())
            row["packed_gate"] = profile["gate"]["pass"]
            for batch, value in profile["timing"].items():
                if not value["pass"]:
                    row["timing"][batch] = {"graph_gate": False}
                    continue
                full_latency = [r["request_ms"] for r in value["full"]]
                narrow = [r["request_ms"] for r in value["compact"]]
                delta = median((a - b) / a for a, b in zip(full_latency, narrow))
                screen_pass = delta >= .03 and all(a > b for a, b in zip(full_latency, narrow))
                row["timing"][batch] = {"full_ms": median(full_latency), "narrow_ms": median(narrow),
                                        "request_reduction": delta, "screen_pass": screen_pass}
                row["accepted_screen"] |= screen_pass
        output["candidates"][path.stem] = row
    for plans_for_method in seq.values():
        for (_, a, an), (_, b, bn) in zip(plans_for_method, plans_for_method[1:]):
            if any(x > y for x, y in zip(a, b)) or an != bn:
                raise ValueError("illegal non-nested Head plan")
    output["nested"] = sorted(seq)
    eligible = {k: v for k, v in output["candidates"].items() if v["accepted_screen"]}
    if eligible:
        mean_memory = {k: sum(v["memory"].values()) / len(v["memory"]) for k, v in eligible.items()}
        best = max(mean_memory.values())
        eligible = {k: v for k, v in eligible.items() if mean_memory[k] >= best - .10}
        output["selected"] = min(eligible, key=lambda k: (eligible[k]["delta_nll"], k))
    else:
        output["selected"] = None
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plans", type=Path)
    p.add_argument("timing", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.plans, args.timing), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
