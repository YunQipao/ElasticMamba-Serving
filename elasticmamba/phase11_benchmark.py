"""Freeze new document clusters and same-passage, equal-token-length QA foils."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import io
import json
import os
from pathlib import Path
import re

from tokenizers import Tokenizer

from .phase9_data import (PROMPT, SOURCE_INFO, catalog, contains, digest, encode,
                          file_digest, normalize, passage_pattern, shingles)
from .phase9_eval import read_fixture
from .phase9_hard import prior_catalog, supplement


def swap_mentions(tok, document, question, alternative):
    aliases = [a for a in question.aliases if contains(document.text, a)]
    if any(contains(alternative, alias) or contains(alias, alternative) for alias in aliases):
        return None
    terms = sorted([alternative, *aliases], key=len, reverse=True)
    pattern = "|".join(passage_pattern(term) for term in terms)
    changed, hits = re.subn(
        pattern, lambda m: question.gold if normalize(m.group()) == normalize(alternative) else alternative,
        document.text, flags=re.IGNORECASE)
    if hits < 2 or changed == document.text:
        return None
    swapped = encode(tok, PROMPT + changed)
    if abs(len(swapped) - len(document.history)) > 12:
        return None
    return swapped


def augment(tok, rows, docs):
    by_doc = {d.id: d for d in docs}
    blank = encode(tok, " ")[0]
    distractor = encode(tok, "\nThe passage ends here. The reader checks a separate archive item. " * 8)[:64]
    for row in rows:
        d = by_doc[row["family"]]
        q = next(q for q in d.questions if q.id == row["id"])
        histories = row["histories"]
        eligible = [by_doc[r["family"]] for r in rows if r["cluster"] != d.cluster
                    and not any(contains(by_doc[r["family"]].text, a) for a in q.aliases)]
        wrong = min(eligible, key=lambda x: (abs(len(x.history) - len(d.history)), digest(q.id+x.id)))
        histories["unrelated"] = (wrong.history + [blank] * len(d.history))[:len(d.history)]
        histories["far"] = d.history + distractor
        for rank, candidate in enumerate(row["choices"]):
            if rank != row["gold"]:
                history = swap_mentions(tok, d, q, tok.decode(candidate).strip())
                if history is not None:
                    histories["counterfactual"] = history
                    row["counterfactual_gold"] = rank
                    break
        for previous in sorted(d.questions, key=lambda p: digest("p10-previous" + p.id)):
            if previous.id != q.id and previous.target[0] != q.target[0] and not any(
                contains(previous.rendered + " " + previous.gold, a) for a in q.aliases
            ):
                histories["second_query"] = d.history + previous.suffix + previous.target
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "primary", "hard", "nq", "trivia", "output", "receipt"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--count", type=int, default=320)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    prior = [prior_catalog(tok, read_fixture(p)) for p in (args.primary, args.hard, args.previous)]
    excluded = tuple(set.union(*sets) for sets in zip(*prior))
    original_clusters = excluded[0].copy()
    output, report = [], {}
    for key, path in (("naturalquestions_blind", args.nq), ("triviaqa_blind", args.trivia)):
        source, _, url, expected = SOURCE_INFO[key]
        if file_digest(path) != expected:
            raise ValueError(f"unexpected source fingerprint for {source}")
        docs = catalog(tok, path, source, train=False)
        # Give the selector a Phase 10 ordering without altering the historical helper.
        unique_docs = {}
        for d in sorted(docs, key=lambda d: (-len(d.questions), d.cluster, tuple(q.id for q in d.questions))):
            if d.id not in excluded[1] and d.cluster not in original_clusters:
                unique_docs.setdefault(d.id, d)
        ordered_docs = [replace(d, id=digest("p11-confirmation-document\n" + d.id)) for d in unique_docs.values()]
        rows, counts = supplement(tok, ordered_docs, args.count, excluded)
        augment(tok, rows, ordered_docs)
        if {r["cluster"] for r in rows} & original_clusters:
            raise ValueError("A Phase 9 document cluster leaked into the holdout")
        report[source] = {**counts, "release": url, "sha256": expected,
                          "conditions": dict(Counter(c for r in rows for c in r["histories"]))}
        output.extend(rows)
    os.umask(0o077)
    with args.output.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as packed:
        with io.TextIOWrapper(packed, encoding="utf-8") as handle:
            json.dump({"train": {}, "eval": {"blind": output}}, handle, ensure_ascii=False, separators=(",", ":"))
    with args.receipt.open("x") as handle:
        json.dump({"fixture_sha256": file_digest(args.output), "tokenizer_sha256": file_digest(args.tokenizer),
                   "sources": report, "samples_use_model_scores": False,
                   "excluded_clusters": len(original_clusters), "cluster_overlap": 0,
                   "primary_sha256": file_digest(args.primary), "hard_sha256": file_digest(args.hard),
                   "counterfactual": "swap two matched verbatim passage spans in place; synthetic edit",
                   "continuous": "append natural previous question and its reference answer"}, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
