"""Aggregate successful isolated timing rounds and recurrent resource ledgers."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summary(directory):
    groups = defaultdict(list)
    excluded = []
    for path in sorted(directory.glob("*.json")):
        row = json.loads(path.read_text())
        required = {"tier", "batch", "prefill", "decode", "round", "correctness"}
        if not required.issubset(row):
            continue
        measurement = row.get("timing", {})
        if not row["correctness"]["pass"] or not measurement.get("graph_pass"):
            excluded.append({"tier": row["tier"], "file": path.name,
                             "reason": "numerical correctness" if not row["correctness"]["pass"] else "Graph gate"})
            continue
        reps = measurement["timing"]["graph"]
        values = {key: median(rep[key] for rep in reps) for key in ("ttft_ms", "tpot_ms", "request_ms")}
        graph_delta = measurement["graph_capture_allocator_delta_bytes"]
        graph_live = max(0, graph_delta["allocated_bytes.all.current"])
        temporary = max(0, measurement["peak_allocated_mixed_process"] -
                        row["unique_resident_model_bytes"] - measurement["cache_bytes"] - graph_live)
        values.update({"round": row["round"], "cold_ms": measurement["cold_request_ms"],
                       "graph_capture_ms": measurement["capture_ms"],
                       "capture_net_reserved_delta_bytes": graph_delta["reserved_bytes.all.current"],
                       "graph_allocated_delta_bytes": graph_live,
                       "residual_steady_active_peak_bytes": temporary,
                       "process_peak_allocated_bytes": max(row["process_peak_before_timing_allocated_bytes"],
                                                            measurement["peak_allocated_mixed_process"]),
                       "process_peak_reserved_bytes": max(row["process_peak_before_timing_reserved_bytes"],
                                                           measurement["peak_reserved_mixed_process"]),
                       "cache_bytes": measurement["cache_bytes"],
                       "model_bytes": row["unique_resident_model_bytes"], "basis_bytes": row["basis_bytes"]})
        if "cache_capacity" in row:
            values["capacity"] = row["cache_capacity"]
        groups[(row["batch"], row["prefill"], row["decode"], row["tier"])].append(values)
    output = {}
    for (batch, prefill, decode, tier), rows in sorted(groups.items()):
        key = f"b{batch}-p{prefill}-d{decode}"
        agg = {name: median(row[name] for row in rows) for name in rows[0] if name not in ("round", "capacity")}
        agg["n_isolated_rounds"] = len(rows)
        agg["rounds"] = rows
        agg["decode_tokens_per_second"] = 1000 * batch / agg["tpot_ms"]
        agg["processed_tokens_per_second"] = 1000 * batch * (prefill + decode) / agg["request_ms"]
        output.setdefault(key, {})[tier] = agg
    for values in output.values():
        for tier, item in values.items():
            if tier in ("Full", "PackedFull"):
                continue
            for baseline in ("Full", "PackedFull"):
                if baseline not in values:
                    continue
                by_round = {row["round"]: row["request_ms"] for row in values[baseline]["rounds"]}
                deltas = [1 - row["request_ms"] / by_round[row["round"]] for row in item["rounds"]
                          if row["round"] in by_round]
                item[f"request_reduction_against_{baseline}"] = deltas
    return {"shapes": output, "excluded": excluded}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    print(json.dumps(summary(args.directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
