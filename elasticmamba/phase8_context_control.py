"""Test how much recovered natural QA depends on the corresponding passage."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_native_language import sha256
from .phase8_data import Prompt, encode
from .phase8_native import allocate_parameters, order_for
from .phase8_native_transfer import score
from .phase8_summary import group_metrics


def matched_conditions(tok, prompts, clusters):
    boundary = encode(tok, "\nQuestion:")
    pad, = encode(tok, "\n")
    source = {}
    for p in prompts:
        ids = tuple(p.ids)
        hits = [i for i in range(len(ids)) if ids[i:i + len(boundary)] == boundary]
        if len(hits) != 1:
            raise ValueError(f"expected one exact question boundary, got {len(hits)}")
        source[p.family] = (ids[:hits[0]], ids[hits[0]:])
    conditions = {"matched_passage": prompts, "question_only": [], "unrelated_passage": []}
    for p in prompts:
        passage, question = source[p.family]
        answer = p.choices[p.gold]
        alternatives = ((abs(len(other) - len(passage)), family, other)
                        for family, (other, _) in source.items()
                        if clusters[family] != clusters[p.family] and answer not in other)
        _, _, unrelated = min(alternatives)
        unrelated = (pad,) * max(0, len(passage) - len(unrelated)) + unrelated[:len(passage)]
        conditions["question_only"].append(replace(p, ids=question))
        conditions["unrelated_passage"].append(replace(p, ids=unrelated + question))
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "data", "basis", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ghost", type=Path)
    parser.add_argument("--adapters", type=Path, nargs="*", default=[])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    data = json.loads(args.data.read_text())
    base = [Prompt(**p) for p in data["prompts"]["natural-qa"] if p["condition"] == "near"]
    clusters = data["qa_clusters"]
    conditions = matched_conditions(tok, base, clusters)
    weights, count = checkpoint(args.model, args.device)
    order = order_for(args.ghost, args.basis)

    def evaluate(model, bases=None):
        return {k: score(model, rows, clusters, args.device, bases=bases) for k, rows in conditions.items()}

    teacher = ReferenceMamba(weights, count)
    rotations = torch.load(args.basis, weights_only=True, map_location="cpu")["q_dt"]
    scores = {"full": evaluate(teacher), "bass": evaluate(teacher, [q[:, :112].to(args.device) for q in rotations])}
    checksums = {}
    for adapter in args.adapters:
        _, rank, _, extent, _ = adapter.stem.split("-")
        model = ReferenceMamba(weights, count, [p[:int(rank)] for p in order])
        allocate_parameters(model, extent)
        state = torch.load(adapter, weights_only=True, map_location=args.device)
        assert set(state) == set(dict(model.named_parameters())), adapter.stem
        model.load_state_dict(state, strict=False)
        scores[adapter.stem] = evaluate(model)
        checksums[adapter.stem] = sha256(adapter)

    rng = np.random.default_rng(85111)
    alpha = .05 / (2 * 8)
    stats = {}
    for k, variants in scores.items():
        stats[k] = {c: group_metrics(rows, variants["matched_passage"], rng, alpha)
                    for c, rows in variants.items()}
        matched = f"A-{k[2:]}"
        if k.startswith("D-") and matched in scores:
            stats[k]["versus_ordinary"] = {
                c: group_metrics(rows, scores[matched][c], rng, alpha) for c, rows in variants.items()
            }
    emit(args.output, {"adapter_sha256": checksums, "statistics": stats, "scores": scores})


if __name__ == "__main__":
    main()
