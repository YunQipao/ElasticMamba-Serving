"""Score frozen native checkpoints on an external natural QA task."""
import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase5_reference import ReferenceMamba, checkpoint
from .phase7_native_language import sha256
from .phase8_data import examples, natural, padded_batch
from .phase8_native import allocate_parameters, order_for
from .phase8_summary import group_metrics


@torch.inference_mode()
def score(model, prompts, clusters, device, bases=None):
    results = []
    ordered = sorted(prompts, key=lambda prompt: len(prompt.ids))
    for start in range(0, len(ordered), 12):
        batch = ordered[start:start + 12]
        ids, end, choices, gold = padded_batch(batch, device)
        logits = model(ids, positions=end, choices=choices, bases=bases)
        loss = logits.log_softmax(-1).gather(1, gold[:, None]).flatten().neg().tolist()
        for prompt, prediction, nll in zip(batch, logits.argmax(-1).tolist(), loss):
            results.append({"family": prompt.family, "cluster": clusters[prompt.family],
                            "condition": prompt.condition, "correct": prediction == prompt.gold,
                            "nll": nll})
    return results


def coverage_sets(families):
    known_articles = {f.cluster for f in families[:72]}
    return {"all": {f.key for f in families},
            "unprobed_paragraphs": {f.key for f in families[72:]},
            "unprobed_articles": {f.key for f in families if f.cluster not in known_articles}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "source", "basis", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ghost", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--adapters", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    families = natural(tok, args.source, args.source, [], "external", 100)
    roles = coverage_sets(families)
    clusters = {f.key: f.cluster for f in families}
    prompts = [p for f in families for p in examples(tok, f, "real", many=False)]
    weights, count = checkpoint(args.model, args.device)
    order = order_for(args.ghost, args.basis)

    def build(rank):
        return ReferenceMamba(weights, count, [row[:rank] for row in order])

    teacher = ReferenceMamba(weights, count)
    bases = torch.load(args.basis, weights_only=True, map_location="cpu")["q_dt"]
    scores = {"full": score(teacher, prompts, clusters, args.device),
              "untrained": score(build(112), prompts, clusters, args.device),
              "bass": score(teacher, prompts, clusters, args.device,
                            bases=[basis[:, :112].to(args.device) for basis in bases])}
    checksums = {}
    for adapter in args.adapters:
        _, rank, _, extent, _ = adapter.stem.split("-")
        model = build(int(rank))
        allocate_parameters(model, extent)
        state = torch.load(adapter, weights_only=True, map_location=args.device)
        assert set(state) == set(dict(model.named_parameters())), adapter.stem
        model.load_state_dict(state, strict=False)
        scores[adapter.stem] = score(model, prompts, clusters, args.device)
        checksums[adapter.stem] = sha256(adapter)
    rng = np.random.default_rng(84911)
    statistics = {}
    for name, records in scores.items():
        ordinary = f"A-{name[2:]}"
        references = ("full", "bass", ordinary) if ordinary in scores and name.startswith("D-") else ("full",)
        statistics[name] = {}
        for role, keys in roles.items():
            if not keys:
                continue
            left = [r for r in records if r["family"] in keys]
            statistics[name][role] = {ref: group_metrics(
                left, [r for r in scores[ref] if r["family"] in keys], rng, .05 / (2 * 8)) for ref in references}
    emit(args.output, {"task": "QuAC four-way first token of majority answer span",
         "device": args.device, "source_sha256": sha256(args.source), "adapter_sha256": checksums,
         "partitions": {k: {"families": len(v), "articles": len({clusters[key] for key in v})}
                        for k, v in roles.items()}, "statistics": statistics, "scores": scores})


if __name__ == "__main__":
    main()
