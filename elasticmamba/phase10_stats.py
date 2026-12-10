"""Document-paired Phase 10 recovery, function and resource summaries."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .phase5_evaluation import emit
from .phase9_stats import QA_METRICS, datum, history_pairs, load, qa_pairs


def comparison_plan(tier):
    pairs = {}
    for budget in ((680, 2732) if tier == "370" else (680,)):
        prefix = lambda layout: f"B-{layout}-10101-ordinary-{budget}"
        pairs.update({
            f"primary-{budget}-vs-fixed96": (prefix("native96"), "fixed-native96"),
            f"primary-{budget}-vs-trained-bass96": (prefix("native96"), prefix("bass96")),
            f"primary-{budget}-vs-adapted-full": (prefix("native96"), prefix("full96")),
        })
    for budget in (84, 680):
        for right in ("fixed-native64", f"B-bass64-10101-ordinary-{budget}",
                      f"B-full64-10101-ordinary-{budget}"):
            pairs[f"64-{budget}-vs-{right}"] = (f"B-native64-10101-ordinary-{budget}", right)
    pairs.update({
        "static-native112-vs-full": ("fixed-native112", "fixed-full"),
        "static-native96-vs-full": ("fixed-native96", "fixed-full"),
        "static-native64-vs-full": ("fixed-native64", "fixed-full"),
        "static-bass96-vs-full": ("fixed-bass96", "fixed-full"),
        "static-bass64-vs-full": ("fixed-bass64", "fixed-full"),
        "ghost2-96-vs-spectrum96": ("ghost2-96", "fixed-native96"),
        "ghost2-64-vs-spectrum64": ("ghost2-64", "fixed-native64"),
        "allocation-protected-vs-uniform": ("protected", "fixed-native96"),
        "allocation-protected-vs-reversed": ("protected", "reversed"),
        "allocation-protected-vs-random": ("protected", "random"),
        "allocation-protected-vs-spar": ("protected", "spar"),
        "allocation-trained-vs-uniform": ("B-protected-10207-ordinary-680", "B-native96-10207-ordinary-680"),
        "training-second-seed-vs-bass": ("B-native96-10207-ordinary-680", "B-bass96-10207-ordinary-680"),
        "training-B-vs-A": ("B-native96-10207-ordinary-680", "A-native96-10207-ordinary-680"),
        "training-112-native-vs-bass": ("B-native112-10207-ordinary-680", "B-bass112-10207-ordinary-680"),
        "training-96-vs-112": ("B-native96-10207-ordinary-680", "B-native112-10207-ordinary-680"),
        "training-64-vs-96": ("B-native64-10101-ordinary-680", "B-native96-10101-ordinary-680"),
        "training-64-vs-bass96": ("B-native64-10101-ordinary-680", "B-bass96-10101-ordinary-680"),
        "training-bass64-vs-bass96": ("B-bass64-10101-ordinary-680", "B-bass96-10101-ordinary-680"),
        "native96-learning-1M-vs-262k": ("B-native96-10101-ordinary-2732", "B-native96-10101-ordinary-680"),
        "bass96-learning-1M-vs-262k": ("B-bass96-10101-ordinary-2732", "B-bass96-10101-ordinary-680"),
        "full-learning-1M-vs-262k": ("B-full96-10101-ordinary-2732", "B-full96-10101-ordinary-680"),
        "training-96-vs-adapted112-long": ("B-native96-10101-ordinary-2732", "B-native112-10207-ordinary-680"),
    })
    return pairs


def rank_discordance(left, right):
    domains = defaultdict(dict)
    rrows = {r["id"]: r for r in right["scores"]["scores"]["blind"]}
    for row in left["scores"]["scores"]["blind"]:
        changed = datum(row, "rank_correct") != datum(rrows[row["id"]], "rank_correct")
        domains[row["source"]][row["cluster"]] = changed
    return {key: float(np.mean(list(values.values()))) for key, values in sorted(domains.items())}


def summarize_quality(directories, tier):
    scores = {}
    for directory in directories:
        for path in sorted(directory.glob("*-quality.json")):
            row = load(path)
            if "blind" in row["scores"]["scores"]:
                scores[row["name"]] = row
    rng = np.random.default_rng(108839)
    pairs = {}
    missing = []
    for label, (left, right) in comparison_plan(tier).items():
        if left not in scores or right not in scores:
            missing.append(label)
            continue
        comparisons = [(scores[left], scores[right])]
        paired_qa = {m: qa_pairs(comparisons, "blind", m, rng, .05) for m in QA_METRICS}
        paired_qa["rank_simultaneous"] = qa_pairs(comparisons, "blind", "rank_correct", rng, .05 / 6)
        old_metrics = {m: history_pairs(comparisons, m, rng, .05 / 8) for m in ("language", "lambada", "unseen")}
        pairs[label] = {"left": left, "right": right, "qa": paired_qa, "historical": old_metrics,
                        "rank_discordance": rank_discordance(*comparisons[0])}
    arms = {}
    for name, row in scores.items():
        hist = row["scores"].get("historical", {})
        arms[name] = {"layout": row["layout"], "sha256": row["checkpoint_sha256"],
                      "qa": row["scores"]["summary"]["blind"],
                      "lambada": [sum(x["correct"] for x in hist.get("lambada", [])), len(hist.get("lambada", []))],
                      "language_doc_mean_nll": float(np.mean([r["nll"] for r in hist["language"]])) if hist else None,
                      "physical_reference": row["fp32_reference_layout"]}
    return {"arms": arms, "pairs": pairs, "not_run_or_missing": missing}


def stratified_cluster_interval(domains, rng, alpha=.05):
    arrays = [np.array([np.mean(values) for values in clusters.values()]) for clusters in domains.values()]
    by_source = {}
    draws = []
    for source, rows in zip(domains, arrays):
        bootstrap = rows[rng.integers(rows.size, size=(16000, rows.size))].mean(1)
        draws.append(bootstrap)
        lo, hi = np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2])
        by_source[source] = {"n": rows.size, "mean": float(rows.mean()), "lo": float(lo), "hi": float(hi)}
    lo, hi = np.quantile(np.stack(draws).mean(0), [alpha / 2, 1 - alpha / 2])
    by_source["macro"] = {"n": sum(x.size for x in arrays), "mean": float(np.mean([x.mean() for x in arrays])),
                          "lo": float(lo), "hi": float(hi)}
    return by_source


def aligned_parts(runs, names, key):
    wanted = {name: {d["id"]: d for d in runs[name][key]} for name in names}
    keys = [set(arm) for arm in wanted.values()]
    if any(domain != keys[0] for domain in keys):
        raise ValueError(f"Different held-out examples for {names}")
    return zip(*(tuple(wanted[name][d] for d in sorted(keys[0])) for name in names))


def summarize_functional(path):
    if not path.is_file():
        return {}
    runs = load(path)["runs"]
    rng = np.random.default_rng(109171)
    evidence_rng = np.random.default_rng(109172)
    out = {"arms": {name: row["summary"] for name, row in runs.items()}, "within_rank": {}, "interactions": {}}
    layouts = ("native96", "native112e96", "full96")
    key = lambda recipe, layout: f"{recipe}-{layout}-10207-ordinary-680"

    def effects(names, signs, alpha):
        if any(name not in runs for name in names):
            return {}
        by_function = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for paired in aligned_parts(runs, names, "scores"):
            meta = paired[0]
            for func in ("qa", "continuation", "reconstruction"):
                values = {}
                for condition in ("correct", "no_passage"):
                    values[condition] = sum(coef * row["scores"][condition][func]["nll"]
                                            for coef, row in zip(signs, paired))
                    by_function[f"{func}:{condition}"][meta["source"]][meta["cluster"]].append(values[condition])
                gap = values["correct"] - values["no_passage"]
                by_function[f"{func}:evidence"][meta["source"]][meta["cluster"]].append(gap)
        return {name: stratified_cluster_interval(sets, evidence_rng if name.endswith(":evidence") else rng, alpha)
                for name, sets in by_function.items()}

    for layout in layouts:
        for recipe in ("Q", "R", "J"):
            row = effects((key(recipe, layout), key("A", layout)), (1, -1), .05)
            if row:
                out["within_rank"][f"{layout}:{recipe}-A"] = row
    for layout in layouts[:2]:
        for recipe in ("Q", "R", "J"):
            row = effects((key(recipe, layout), key("A", layout), key(recipe, "full96"), key("A", "full96")),
                          (1, -1, -1, 1), .05 / 9)
            if row:
                out["interactions"][f"{layout}-versus-full:{recipe}-A"] = row
    # Direct Q−R is a supporting check against the short-budget CPU contrast.
    names = (key("Q", "native96"), key("R", "native96"), key("Q", "full96"), key("R", "full96"))
    contrast = effects(names, (1, -1, -1, 1), .05 / 6)
    if contrast:
        out["q_r_diagnostic"] = contrast
    out["matched_endpoints"] = {}
    for layout in layouts[:2]:
        for recipe in ("A", "J"):
            contrast = effects((key(recipe, layout), key(recipe, "full96")), (1, -1), .05 / 6)
            if contrast:
                out["matched_endpoints"][f"{layout}-versus-full:{recipe}"] = contrast
    return out


def summarize_b_adaptation(path):
    if not path.is_file():
        return {}
    runs = load(path)["runs"]
    rng = np.random.default_rng(106924)
    result = {"levels": {name: r["summary"] for name, r in runs.items()}, "paired_contrasts": {}}

    def contrasts(label, names, weights):
        if not all(name in runs for name in names):
            return
        domains = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for rows in aligned_parts(runs, names, "scores"):
            source, unit = rows[0]["source"], rows[0]["cluster"]
            for function in ("qa", "continuation", "reconstruction"):
                values = {}
                for condition in ("correct", "no_passage"):
                    values[condition] = sum(weight * row["scores"][condition][function]["nll"]
                                            for row, weight in zip(rows, weights))
                    domains[f"{function}:{condition}"][source][unit].append(values[condition])
                domains[f"{function}:evidence"][source][unit].append(values["correct"] - values["no_passage"])
        result["paired_contrasts"][label] = {
            key: stratified_cluster_interval(value, rng, .05 / 12) for key, value in domains.items()
        }

    for rank in (64, 96):
        native = f"B-native{rank}-10101-ordinary-680"
        full = f"B-full{rank}-10101-ordinary-680"
        contrasts(f"native{rank}-vs-adapted-full", (native, full), (1, -1))
        contrasts(f"native{rank}-vs-initial", (native, f"fixed-native{rank}"), (1, -1))
        contrasts(f"native{rank}-recovery-vs-full-recovery",
                  (native, f"fixed-native{rank}", full, "fixed-full"), (1, -1, -1, 1))
    contrasts("trained-64-vs-96", ("B-native64-10101-ordinary-680", "B-native96-10101-ordinary-680"), (1, -1))
    return result


def summarize_qr(path, steps):
    if not path.is_file():
        return {}
    runs = load(path)["runs"]
    result = {"levels": {name: r["summary"] for name, r in runs.items()}, "interaction": {}}
    names = tuple(f"{recipe}-{layout}-10207-ordinary-{steps}"
                  for layout in ("native96", "full96") for recipe in ("Q", "R"))
    if not all(n in runs for n in names):
        return result
    rng = np.random.default_rng(100320)
    domains = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for native_q, native_r, full_q, full_r in aligned_parts(runs, names, "scores"):
        source = native_q["source"]
        cluster = native_q["cluster"]
        for function in ("qa", "continuation", "reconstruction"):
            for condition in ("correct", "no_passage"):
                scores = [x["scores"][condition][function]["nll"] for x in (native_q, native_r, full_q, full_r)]
                native_diff = scores[0] - scores[1]
                full_diff = scores[2] - scores[3]
                for label, value in (("native", native_diff), ("full", full_diff),
                                     ("interaction", native_diff - full_diff)):
                    domains[f"{function}:{condition}:{label}"][source][cluster].append(value)
    result["interaction"] = {key: stratified_cluster_interval(values, rng, .05 / 6) for key, values in domains.items()}
    return result


def matched_full(name, runs):
    full = name.replace("-native", "-full").replace("-bass", "-full")
    return full if full != name and full in runs else None


def summarize_dialogue(path):
    if not path.is_file():
        return {}
    runs = load(path)["runs"]
    rng = np.random.default_rng(106211)
    reference_rngs = {"matched_full": np.random.default_rng(107102), "matched_bass": np.random.default_rng(107104)}
    output = {}
    baseline = "fixed-full"
    for name in runs:
        scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        adapted_full = matched_full(name, runs)
        bass = name.replace("-native", "-bass")
        adapted = {}
        if adapted_full:
            adapted["matched_full"] = adapted_full
        if name != bass and bass in runs and not name.startswith("fixed-"):
            adapted["matched_bass"] = bass
        names = (name, baseline, *adapted.values())
        for current, reference, *others in aligned_parts(runs, names, "dialogue"):
            domain, cluster = current["source"], current["cluster"]
            metrics = current["scores"]["gold_prior_dialogue"].keys()
            for metric in ("nll", "em", "f1"):
                if metric not in metrics:
                    continue
                a = current["scores"]["gold_prior_dialogue"][metric]
                b = current["scores"]["independent_question"][metric]
                c = reference["scores"]["gold_prior_dialogue"][metric]
                d = reference["scores"]["independent_question"][metric]
                for label, val in (("dialogue", a), ("independent", b), ("history_effect", a - b),
                                   ("dialogue_vs_full", a - c), ("interaction_vs_full", (a - b) - (c - d))):
                    scores[f"{label}:{metric}"][domain][cluster].append(val)
                for label, other in zip(adapted, others):
                    other_dialogue = other["scores"]["gold_prior_dialogue"][metric]
                    other_independent = other["scores"]["independent_question"][metric]
                    scores[f"dialogue_vs_{label}:{metric}"][domain][cluster].append(a - other_dialogue)
                    scores[f"interaction_vs_{label}:{metric}"][domain][cluster].append(
                        (a - b) - (other_dialogue - other_independent))
        output[name] = {}
        for metric, values in scores.items():
            label = metric.split("_vs_")[-1].split(":")[0]
            output[name][metric] = stratified_cluster_interval(values, reference_rngs.get(label, rng))
    return output


def summarize_resource(directory):
    results = defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        row = load(path)
        label = path.stem.rsplit("-", 2)[0] + f":batch{row['batch']}"
        if (row["prefill"], row["decode"]) != (128, 128):
            label += f":{row['prefill']}/{row['decode']}"
        report = {key: row[key] for key in ("basis_bytes", "conv_bytes", "ssm_bytes", "passed",
                  "weight_and_packed_buffer_bytes", "precision", "checkpoint_sha256", "quality_sha256", "prefill", "decode")}
        report["process"] = path.stem.rsplit("-", 1)[1]
        if "benchmark" in row:
            bench = row["benchmark"]
            report.update({k: bench[k] for k in ("cold_request_ms", "capture_ms", "peak_allocated_mixed_process",
                           "peak_reserved_mixed_process", "graph_capture_allocator_delta_bytes", "graph_pass")})
            for mode, measurements in bench["timing"].items():
                report[mode] = {k: float(np.median([m[k] for m in measurements])) for k in measurements[0]} if measurements else {}
        results[label].append(report)
    return dict(results)


def summarize_recall(path):
    if not path.is_file():
        return {}
    raw = load(path)
    rng = np.random.default_rng(100097)
    reference_rngs = {"matched_full": np.random.default_rng(107103), "matched_bass": np.random.default_rng(107105)}
    out = {}
    baseline = {(x["id"], x["condition"]): x for x in raw["fixed-full"]["scores"]}
    for name, row in raw.items():
        full = matched_full(name, raw)
        bass = name.replace("-native", "-bass")
        peers = {}
        if full:
            peers["matched_full"] = {(x["id"], x["condition"]): x for x in raw[full]["scores"]}
        if name != bass and bass in raw and not name.startswith("fixed-"):
            peers["matched_bass"] = {(x["id"], x["condition"]): x for x in raw[bass]["scores"]}
        results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for entry in row["scores"]:
            key = (entry["id"], entry["condition"])
            ref = baseline[key]
            distance, load_level, lifecycle = entry["condition"].split(":")
            domain = entry["domain"]
            for label in (f"{distance}:{lifecycle}", f"{distance}:{load_level}:{lifecycle}"):
                for outcome, val in (("correct", entry["correct"]),
                                     ("difference", int(entry["correct"]) - int(ref["correct"])),
                                     ("margin_difference", entry["margin"]-ref["margin"])):
                    results[f"{label}:{outcome}"][domain][entry["id"]].append(val)
                for ref_label, lookup in peers.items():
                    delta = int(entry["correct"]) - int(lookup[key]["correct"])
                    results[f"{label}:difference_to_{ref_label}"][domain][entry["id"]].append(delta)
        out[name] = {label: stratified_cluster_interval(domains, reference_rngs.get(label.split("_to_")[-1], rng),
                                                        alpha=.05 / 6)
                     for label, domains in results.items()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--confirm-records", type=Path)
    parser.add_argument("--cost64-records", type=Path)
    parser.add_argument("--retry-records", type=Path)
    parser.add_argument("--cpu-function-records", type=Path)
    parser.add_argument("--cpu-quality-records", type=Path, nargs="+", default=[])
    parser.add_argument("--cpu-interaction-records", type=Path, nargs="+", default=[])
    parser.add_argument("--cpu-interaction680-records", type=Path)
    parser.add_argument("--cpu-recall-records", type=Path)
    parser.add_argument("--cpu-dialogue-records", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for tier in ("370", "130"):
        base = args.records / tier
        confirm = args.confirm_records / tier if args.confirm_records else None
        packed = summarize_resource(base / "perf")
        if confirm:
            packed.update(summarize_resource(confirm / "perf"))
        if args.cost64_records:
            packed.update(summarize_resource(args.cost64_records / tier / "perf"))
        if args.retry_records:
            reruns = summarize_resource(args.retry_records / tier / "perf")
            for name, new in reruns.items():
                if name.startswith("B-"):
                    packed.setdefault(name, []).extend(new)
                else:
                    # Static reruns replace timing that could overlap another GPU process.
                    # The original execution rows and failures remain in the raw receipt.
                    packed[name] = new
        short_qr = {}
        for directory in args.cpu_interaction_records:
            result = summarize_qr(directory / tier / "functional.json", 84)
            if result:
                short_qr = result
        results[tier] = {"quality": summarize_quality([base / "quality"], tier),
                         "cpu_quality": summarize_quality([d / tier for d in args.cpu_quality_records], tier)
                                        if args.cpu_quality_records else {},
                         "function": summarize_functional(base / "functional.json"),
                         "b_function": summarize_b_adaptation(args.cpu_function_records / tier / "functional.json")
                                       if args.cpu_function_records else {},
                         "short_qr": short_qr,
                         "cpu_qr_680": summarize_qr(args.cpu_interaction680_records / tier / "functional.json", 680)
                                       if args.cpu_interaction680_records else {},
                         "dialogue": summarize_dialogue(base / "dialogue.json"),
                         "cpu_dialogue": summarize_dialogue(args.cpu_dialogue_records / tier / "dialogue.json")
                                         if args.cpu_dialogue_records else {},
                         "recall": summarize_recall(confirm / "recall.json") if confirm else {},
                         "cpu_recall": summarize_recall(args.cpu_recall_records / tier / "recall.json")
                                       if args.cpu_recall_records else {},
                         "packed": packed}
    emit(args.output, results)


if __name__ == "__main__":
    main()
