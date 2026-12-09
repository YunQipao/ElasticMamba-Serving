"""Score three gold futures from one held-out document's low-rank carry."""

import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase9_data import digest, encode, file_digest, normalize
from .phase9_eval import clustered, read_fixture
from .phase9_future import fork_sequence_scores
from .phase9_native import Models


PRIMARY_SHA256 = {
    "7f86fc475062b33870f0e25706cd8307fa358abd3b72b9e9b9bb5df93bc075d1",
    "4fc1269105395dbf4838ca4faffd0abffc7d0bf3f5eb397facded821def04ae2",
}
TOKENIZER_SHA256 = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
FUNCTIONS = ("qa", "continuation", "reconstruction")
LOCATOR_TOKENS, EXCERPT_TOKENS = 6, 5


def reconstruction(tok, row):
    history = row["histories"]["correct"]
    visible = tok.decode(history, skip_special_tokens=False)
    offsets = range(10, len(history) - EXCERPT_TOKENS + 1)
    offsets = sorted(offsets, key=lambda k: digest(f"p9-function-span\n{row['family']}\n{k}"))
    for start in offsets:
        cue = tok.decode(history[start - LOCATOR_TOKENS:start], skip_special_tokens=False)
        target_ids = history[start:start + EXCERPT_TOKENS]
        target = tok.decode(target_ids, skip_special_tokens=False)
        if not (cue.startswith(" ") and target.startswith(" ")):
            continue
        if any(c in cue + target for c in ("\ufffd", "\n", "\r", "\t")):
            continue
        locator = cue.strip()
        answer = normalize(target)
        if not locator or not answer or answer in normalize(locator) or visible.count(locator) != 1:
            continue
        # Verify that the decoded locator and excerpt are adjacent in the observed history.
        if cue + target not in visible:
            continue
        suffix = encode(tok, f"\nQuote the next words in the passage after {json.dumps(locator, ensure_ascii=False)}:")
        return suffix, target_ids
    return None


def select(fixture, tok, per_source):
    buckets = defaultdict(list)
    for row in fixture["eval"]["blind"]:
        buckets[row["source"]].append(row)
    cases, skipped = [], Counter()
    for source, candidates in sorted(buckets.items()):
        selected_clusters = set()
        candidates.sort(key=lambda row: digest(f"p9-function-doc\n{source}\n{row['cluster']}\n{row['id']}"))
        for row in candidates:
            if len(selected_clusters) == per_source:
                break
            if row["cluster"] in selected_clusters:
                continue
            quote = reconstruction(tok, row)
            if quote is None:
                skipped[source] += 1
                continue
            cases.append({"id": row["id"], "cluster": row["cluster"], "source": source,
                          "history": row["histories"]["correct"],
                          "future": ((row["suffix"], row["choices"][row["gold"]]),
                                     ([], row["continuation"]), quote)})
            selected_clusters.add(row["cluster"])
        if len(selected_clusters) != per_source:
            raise ValueError(f"Too few eligible {source} document groups for the frozen functional subset")
    return cases, dict(skipped)


def pack(cases, histories, device):
    prefix = torch.tensor([h[:-1] for h in histories], device=device)
    sequences, positions, labels = [], [], []
    for case, history in zip(cases, histories):
        seqs, indices, gold = [], [], []
        for cue, target in case["future"]:
            # The last history token predicts the initial continuation token.
            # All other supplied answer tokens are the ordinary causal teacher-forcing prefix.
            seqs.append(history[-1:] + cue + target[:-1])
            indices.append(list(range(len(cue), len(cue) + len(target))))
            gold.append(target)
        sequences.append(seqs)
        positions.append(indices)
        labels.append(gold)

    def padded(rows, fill):
        width = max(len(row) for group in rows for row in group)
        return torch.tensor([[row + [fill] * (width - len(row)) for row in group] for group in rows], device=device)

    suffixes = padded(sequences, 0)
    pos = padded(positions, 0)
    target = padded(labels, -100)
    return prefix, suffixes, pos, target


@torch.inference_mode()
def score(model, cases, tok, device, *, bases=None, no_passage=False, batch=4):
    started = time.perf_counter()
    empty_history = encode(tok, "Passage:\n")
    rows = [{"id": digest("p9-functional-id\n" + c["id"]),
             "cluster": digest("p9-functional-cluster\n" + c["cluster"]),
             "source": c["source"], "history_tokens": len(c["history"]), "scores": {}} for c in cases]
    for condition in ("correct", "no_passage") if no_passage else ("correct",):
        histories = [c["history"] if condition == "correct" else empty_history for c in cases]
        length_groups = defaultdict(list)
        for i, history in enumerate(histories):
            length_groups[len(history)].append(i)
        for group in length_groups.values():
            for start in range(0, len(group), batch):
                ix = group[start:start + batch]
                p, suffix, pos, target = pack([cases[i] for i in ix], [histories[i] for i in ix], device)
                valid = target.ne(-100)
                logits = fork_sequence_scores(model, p, suffix, pos, bases=bases, mask=valid)
                losses = F.cross_entropy(logits.float().flatten(0, 2), target.flatten(), ignore_index=-100,
                                         reduction="none").reshape_as(target)
                n = valid.sum(-1)
                means = losses.sum(-1) / n
                for i, values, counts in zip(ix, means.tolist(), n.tolist()):
                    rows[i]["scores"][condition] = {kind: {"nll": round(value, 6), "n": number}
                                                     for kind, value, number in zip(FUNCTIONS, values, counts)}
    summary = {}
    rng = np.random.default_rng(94691)
    for source in sorted({r["source"] for r in rows}):
        subset = [r for r in rows if r["source"] == source]
        summary[source] = {}
        for condition in rows[0]["scores"]:
            summary[source][condition] = {kind: clustered(subset, lambda r: r["scores"][condition][kind]["nll"], rng)
                                          for kind in FUNCTIONS}
        if no_passage:
            summary[source]["correct_minus_no_passage"] = {
                kind: clustered(subset, lambda r: r["scores"]["correct"][kind]["nll"]
                                - r["scores"]["no_passage"][kind]["nll"], rng) for kind in FUNCTIONS}
    return {"scores": rows, "summary": summary, "wall_s": round(time.perf_counter() - started, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "fixture", "basis", "output", "ghost", "quality-dir"):
        parser.add_argument("--" + name, type=Path, required=name not in ("ghost", "quality-dir"))
    parser.add_argument("--evaluate", nargs="+", default=["fixed-full:full:"], metavar="NAME:LAYOUT:ADAPTER")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--no-passage", action="store_true")
    args = parser.parse_args()
    fixture_digest = file_digest(args.fixture)
    if fixture_digest not in PRIMARY_SHA256 or file_digest(args.tokenizer) != TOKENIZER_SHA256:
        raise ValueError("expected the frozen primary data and tokenizer")
    if args.batch < 1:
        parser.error("batch must be positive")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    cases, skipped = select(read_fixture(args.fixture), tok, 48)
    models = Models(args.model, args.ghost, args.basis, args.device)
    result = {"fixture_sha256": fixture_digest, "tokenizer_sha256": TOKENIZER_SHA256,
              "base_weights_sha256": file_digest(args.model / "pytorch_model.bin"),
              "basis_sha256": file_digest(args.basis), "order_sha256": file_digest(args.ghost) if args.ghost else None,
              "method": "full-vocabulary teacher-forced token-mean NLL from one forked physical document state",
              "documents": dict(Counter(c["source"] for c in cases)), "skipped_no_locator": skipped,
              "locator_tokens": LOCATOR_TOKENS, "excerpt_tokens": EXCERPT_TOKENS, "runs": {}}
    for specification in args.evaluate:
        name, layout, adapter = specification.split(":", 2)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in result["runs"]:
            raise ValueError("use distinct public run labels")
        model, bases = models.build(layout, train=bool(adapter))
        checkpoint_digest = None
        if adapter:
            path = Path(adapter)
            checkpoint_digest = file_digest(path)
            if args.quality_dir is not None:
                anchor = json.loads((args.quality_dir / f"{path.stem}-quality.json").read_text())
                if (anchor["checkpoint_sha256"], anchor["layout"]) != (checkpoint_digest, layout):
                    raise ValueError("quality and functional evaluations use different weights or layouts")
            weights = torch.load(path, weights_only=True, map_location="cpu")
            if set(weights) != set(dict(model.named_parameters())):
                raise ValueError("adapter keys do not match the requested layout")
            model.load_state_dict(weights, strict=False)
            for layer in model.layers:
                layer.merge_bc()
            del weights
        scores = score(model, cases, tok, args.device, bases=bases, no_passage=args.no_passage, batch=args.batch)
        result["runs"][name] = {"layout": layout, "checkpoint_sha256": checkpoint_digest, **scores}
        emit(args.output, result)
        del model, bases
        gc.collect()


if __name__ == "__main__":
    main()
