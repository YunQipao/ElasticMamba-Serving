"""Compile a fresh CoQA document holdout for independent and sequential requests."""
import argparse
from collections import Counter
import gzip
import io
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

from .phase9_data import PROMPT, contains, digest, encode, file_digest, normalize, shingles
from .phase9_eval import read_fixture
from .phase9_hard import prior_catalog


SOURCE_SHA256 = "dfa367a9733ce53222918d0231d9b3bedc2b8ee831a2845f62dfc70701f2540a"


def compile_dialogue(raw, tok, phase9_spans, quota):
    counts, rows = Counter(), []
    used = set(phase9_spans)
    excluded = Counter()
    for story in sorted(raw["data"], key=lambda d: digest("p10-coqa:" + d["id"])):
        source = story["source"]
        if counts[source] >= quota:
            continue
        full_passage = PROMPT + story["story"]
        sequence = tok.encode(full_passage, add_special_tokens=False)
        if not 65 <= len(sequence.ids) <= 420:
            excluded["length"] += 1
            continue
        text_windows = shingles(story["story"])
        if used.intersection(text_windows):
            excluded["duplicate_shingle"] += 1
            continue
        context_script = ""
        cluster = digest("p10-coqa:" + story["id"])
        group = []
        if len(story["questions"]) != len(story["answers"]):
            raise ValueError("unequal question and answer counts")
        for question, answer in zip(story["questions"][:5], story["answers"][:5]):
            turn = question["turn_id"]
            if turn != answer["turn_id"]:
                raise ValueError("unaligned official dialogue")
            q = question["input_text"].strip()
            a = answer["input_text"].strip()
            alias_bank = list(dict.fromkeys([a] + [x[turn-1]["input_text"].strip()
                                   for x in story["additional_answers"].values() if len(x) >= turn]))
            aliases = [x for x in alias_bank if normalize(x)]
            target = encode(tok, " " + a)
            suffix = f"\nQuestion: {q}\nAnswer:"
            eligible = (turn > 1 and 1 <= len(target) <= 10 and normalize(a) not in ("yes", "no", "unknown")
                        and contains(full_passage, a) and not any(contains(context_script + q, x) for x in aliases))
            if eligible:
                group.append({"id": digest(cluster + str(turn)), "cluster": cluster, "source": source, "turn": turn,
                              "history": sequence.ids, "prior": encode(tok, context_script), "suffix": encode(tok, suffix),
                              "target": target, "aliases": aliases})
            context_script += suffix + " " + a
        if group:
            rows.extend(group)
            counts[source] += 1
            used.update(text_windows)
    return rows, dict(counts), dict(excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coqa", "tokenizer", "primary", "hard", "blind", "output", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--quota", type=int, default=20)
    args = parser.parse_args()
    if file_digest(args.coqa) != SOURCE_SHA256:
        raise ValueError("CoQA download does not match the Stanford release")
    tok = Tokenizer.from_file(str(args.tokenizer))
    seen = set.union(*(prior_catalog(tok, read_fixture(p))[-1] for p in (args.primary, args.hard, args.blind)))
    rows, counts, skips = compile_dialogue(read_fixture(args.coqa), tok, seen, args.quota)
    if sum(counts.values()) < 60:
        raise ValueError("fewer than 60 independent eligible conversation clusters")
    os.umask(0o077)
    with args.output.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False, separators=(",", ":"))
    with args.receipt.open("x") as handle:
        json.dump({"source_sha256": SOURCE_SHA256, "fixture_sha256": file_digest(args.output),
                   "cluster_counts": counts, "turn_count": len(rows), "eligibility_skips": skips,
                   "quota_per_source": args.quota, "history_tokens_maximum": 420,
                   "scoring": "local diagnostic, independently prompted EM/F1 and teacher-forced gold preceding turns"},
                  handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
