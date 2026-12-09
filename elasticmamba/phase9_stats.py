"""Source- and document-paired Phase 9 estimates over frozen checkpoints."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .phase5_evaluation import emit


def load(path):
    return json.loads(path.read_text())


def interval(values, rng, alpha=.05):
    x = np.asarray(values, dtype=float)
    if not x.size:
        return None
    means = x[rng.integers(x.size, size=(10000, x.size))].mean(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"clusters": x.size, "mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def datum(row, metric):
    condition = row["scores"]
    if metric == "evidence_none":
        return evidence_delta(condition, "none", "rank_correct")
    if metric == "evidence_other":
        return evidence_delta(condition, "unrelated", "rank_correct")
    if metric == "margin_evidence":
        return evidence_delta(condition, "unrelated", "original_margin")
    if metric in ("counterfactual_flip", "continuation_nll"):
        return row.get(metric)
    if metric == "far_rank":
        return condition.get("far", {}).get("rank_correct")
    if metric == "second_rank":
        return condition.get("second_query", {}).get("rank_correct")
    return condition["correct"].get(metric)


def evidence_delta(conditions, control, key):
    if control not in conditions:
        return None
    return float(conditions["correct"][key]) - float(conditions[control][key])


QA_METRICS = ("rank_correct", "first_correct", "evidence_none", "evidence_other", "margin_evidence",
              "counterfactual_flip", "open_em", "open_f1", "continuation_nll", "far_rank", "second_rank")


def qa_pairs(pairs, split, metric, rng, alpha):
    units = defaultdict(lambda: defaultdict(list))
    for left, right in pairs:
        if split not in left["scores"]["scores"] or split not in right["scores"]["scores"]:
            continue
        lrows = left["scores"]["scores"][split]
        rrows = {row["id"]: row for row in right["scores"]["scores"][split]}
        if set(rrows) != {row["id"] for row in lrows}:
            raise ValueError("paired checkpoints use different QA examples")
        for row in lrows:
            ref = rrows[row["id"]]
            a, b = datum(row, metric), datum(ref, metric)
            if a is not None and b is not None:
                units[row["source"]][row["cluster"]].append(float(a) - float(b))
    per_source = {source: [float(np.mean(v)) for v in groups.values()] for source, groups in units.items()}
    stats = {source: interval(v, rng, alpha) for source, v in sorted(per_source.items())}
    if len(per_source) > 1:
        arrays = [np.asarray(v) for _, v in sorted(per_source.items())]
        macro = np.stack([x[rng.integers(x.size, size=(10000, x.size))].mean(1) for x in arrays]).mean(0)
        lo, hi = np.quantile(macro, [alpha / 2, 1 - alpha / 2])
        stats["macro"] = {"clusters": sum(x.size for x in arrays), "mean": float(np.mean([x.mean() for x in arrays])),
                          "lo": float(lo), "hi": float(hi)}
    return stats


def rowkey(row):
    return (row.get("family", row.get("document_sha256")), row.get("condition"))


def history_pairs(pairs, role, rng, alpha):
    units = defaultdict(list)
    for left, right in pairs:
        if role == "quac_first_token":
            rows, refs = (x["scores"].get(role, []) for x in (left,right))
        else:
            rows, refs = (x["scores"].get("historical", {}).get(role, []) for x in (left,right))
        if not rows or not refs:
            continue  # Some fixed-capacity controls omit the optional QuAC diagnostic.
        lookup = {rowkey(row): row for row in refs}
        if set(lookup) != {rowkey(row) for row in rows}:
            raise ValueError(f"unpaired historical role {role}")
        for row in rows:
            ref = lookup[rowkey(row)]
            field = "correct" if "correct" in row else "nll"
            groups = ["all"]
            if role == "unseen":
                groups.append(":".join((row.get("domain", "unknown"), row.get("condition", "unknown"))))
            for group in groups:
                units[(group, row.get("cluster", rowkey(row)[0]))].append(float(row[field]) - float(ref[field]))
    samples = defaultdict(list)
    for (group, _), scores in units.items():
        samples[group].append(float(np.mean(scores)))
    return {group: interval(values,rng,alpha) for group,values in sorted(samples.items())}


def tag(recipe, layout, seed, objective="ordinary", steps=680):
    return f"{recipe}-{layout}-{seed}-{objective}-{steps}"


def plan(seeds):
    groups = {}
    for candidate, ref in (("C", "A"), ("C", "B"), ("D", "B"), ("D", "A"), ("D", "C")):
        groups[f"{candidate}-vs-{ref}"] = [(tag(candidate,"native112",s),tag(ref,"native112",s)) for s in seeds]
    groups["B-vs-A"] = [(tag("B","native112",s),tag("A","native112",s)) for s in seeds]
    for candidate in ("C","D"):
        for name, layout in (("trained-bass","bass"),("adapted-full","full-adapt")):
            groups[f"{candidate}-vs-{name}"] = [(tag(candidate,"native112",s),tag(candidate,layout,s)) for s in seeds]
        for control in ("fixed-full","fixed-bass","fixed-native112","phase8-D","fixed-spar"):
            groups[f"{candidate}-vs-{control}"] = [(tag(candidate,"native112",s),control) for s in seeds]
    for a,b in (("fixed-native112","fixed-full"), ("fixed-native96","fixed-native112"),
                ("fixed-native64","fixed-native112"), ("fixed-bass","fixed-full"), ("fixed-spar","fixed-bass")):
        groups[f"{a}-vs-{b}"] = [(a,b)]
    groups["robust-vs-grouped"] = [(tag("C","native112",94101,"robust"),tag("C","native112",94101,"grouped"))]
    for kind in ("qa", "continuation", "reconstruction"):
        groups[f"omit-{kind}-vs-C"] = [(tag("C","native112",94101,f"omit-{kind}"),
                                           tag("C","native112",94101))]
    return groups


def summarize(root):
    result = {}
    for model in ("130", "370"):
        folder = root / model
        records = {p.name.removesuffix("-quality.json"):load(p) for p in folder.glob("*-quality.json")}
        if not records:
            continue
        results = {}
        seeds = (94101,94207) if model == "370" else (94101,)
        for name, tags in plan(seeds).items():
            if not all(a in records and b in records for a,b in tags):
                continue
            rng = np.random.default_rng(int(hashlib.sha256(f"{model}-{name}".encode()).hexdigest()[:16],16))
            pairs = [(records[a],records[b]) for a,b in tags]
            alpha = .05 / 14  # Seven primary contrasts across two held-out sources.
            results[name] = {
                "checkpoint_pairs": tags,
                "blind": {metric:qa_pairs(pairs,"blind",metric,rng,alpha if metric=="rank_correct" else .05)
                          for metric in QA_METRICS},
                "validation": {metric:qa_pairs(pairs,"validation",metric,rng,.05) for metric in QA_METRICS},
                "historical": {role:history_pairs(pairs,role,rng,.05 / 14 if role in ("language","lambada","unseen") else .05)
                               for role in ("quac_first_token","language","lambada","unseen","seen")},
            }
        result[model] = {"scores":{name:{"qa": value["scores"]["summary"],
                                         "layout":value["fp32_reference_layout"],
                                         "checkpoint_sha256":value["checkpoint_sha256"]}
                                    for name,value in sorted(records.items())},"contrasts":results}
    return result


def functional_contrasts(root):
    def runs(name):
        path = root / f"{name}.json"
        return load(path)["runs"] if path.exists() else {}

    large = runs("primary370")
    small = runs("primary130") | runs("ablation130")
    result = {}
    for label, data, key, reference in (
        ("370-robust-vs-grouped",large,tag("C","native112",94101,"robust"),tag("C","native112",94101,"grouped")),
        ("370-native-vs-trained-bass",large,tag("C","native112",94101),tag("C","bass",94101)),
        *((f"130-omit-{k}-vs-C",small,tag("C","native112",94101,f"omit-{k}"),tag("C","native112",94101))
          for k in ("qa", "continuation", "reconstruction")),
    ):
        if key not in data or reference not in data:
            continue
        lookup = {row["id"]:row for row in data[reference]["scores"]}
        target = data[key]["scores"]
        if set(lookup) != {row["id"] for row in target}:
            raise ValueError("nonmatching functional holdouts")
        rng = np.random.default_rng(94101)
        scopes = defaultdict(lambda: defaultdict(list))
        for row in target:
            ref = lookup[row["id"]]
            for condition in row["scores"]:
                if condition not in ref["scores"]:
                    continue
                for task in ("qa","continuation","reconstruction"):
                    left = row["scores"][condition][task]["nll"]
                    right = ref["scores"][condition][task]["nll"]
                    scopes[(row["source"],condition,task)][row["cluster"]].append(left - right)
        result[label] = {": ".join(k):interval([np.mean(v) for v in by.values()],rng,.05/6)
                         for k,by in sorted(scopes.items())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--records", type=Path)
    mode.add_argument("--functional", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    emit(args.output, summarize(args.records) if args.records else functional_contrasts(args.functional))


if __name__ == "__main__":
    main()
