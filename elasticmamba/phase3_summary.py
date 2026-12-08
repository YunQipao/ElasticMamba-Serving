"""Reduce real CUDA traces at the run level while preserving paired rounds."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summary(root):
    groups = defaultdict(list)
    for filename in sorted(root.rglob("*.json")):
        row = json.loads(filename.read_text())
        if not isinstance(row, dict) or "goodput" not in row:
            continue
        key = (row["tier"], row["admission"], row["budget_mib"], row["workload"],
               row.get("pause_policy","none") if row.get("pause_every") else "none",
               row.get("pause_every",0), row.get("allocator_limit_mib"))
        groups[key].append(row)
    fields = ("goodput", "request_per_s", "decode_tokens_per_s", "slo_completed", "elapsed_s",
              "arena_cache_bytes", "graph_pool_bytes", "shared_resident_bytes",
              "peak_allocated_bytes", "peak_reserved_bytes", "state_copy_device_ms",
              "host_offload_ms", "host_restore_ms", "peak_paused")
    output = []
    for (tier, admission, budget, load, pause, fraction, allocator), rows in sorted(
            groups.items(), key=lambda entry: tuple(str(x) for x in entry[0])):
        rows.sort(key=lambda r: r["round"])
        result = {name: median(row.get(name,0.) for row in rows) for name in fields}
        result.update({"tier":tier,"mode":admission,"recurrent_mib":budget,"workload":load,
                       "pause":pause,"fraction":1/fraction if fraction else 0,"allocator_mib":allocator,
                       "percentiles_ms":{k: [median(row["percentiles_ms"][k][i] for row in rows)
                                             for i in range(3)] for k in ("ttft","tpot","e2e")},
                       "p95_ms":{k: median(row["percentiles_ms"][k][1] for row in rows)
                                for k in ("ttft","tpot","e2e")},
                       "goodput_rounds":[row["goodput"] for row in rows],
                       "slots":rows[0]["batch_slots"],
                       "sum_of_per_tier_peak_active":max(sum(row["peak_active_by_tier"]) for row in rows)})
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.path),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
