"""Compile a private same-passage distractor supplement for Phase 9."""

import argparse
from collections import Counter
import gzip
import io
import json
import os
from pathlib import Path
import re

from tokenizers import Tokenizer

from .phase9_data import SOURCE_INFO, catalog, contains, digest, encode, file_digest, normalize, passage_pattern, shingles
from .phase9_eval import read_fixture


WORD = re.compile(r"[^\W\d_]+(?:[’'\-][^\W\d_]+)*|\d+(?:[.,:/-]\d+)*")
NUMBER = re.compile(r"[-+]?\s*\d[\d.,:/-]*\s*[%°]?")
YEAR = re.compile(r"(?:1\d{3}|20\d{2})")
MONTH = re.compile(r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b", re.I)
QUESTION = re.compile(r"^\s*Question:\s*(.*?)\s*Answer:\s*$", re.S)
CONNECTORS = {"a", "an", "and", "at", "by", "de", "for", "from", "in", "of", "on", "the", "to", "van", "von"}
STOP = CONNECTORS | {"are", "as", "been", "but", "he", "her", "his", "is", "it", "its", "not", "or",
                     "that", "their", "they", "this", "was", "were", "when", "which", "who", "with", "you"}


def mention_class(value):
    if YEAR.fullmatch(value):
        return "year"
    if NUMBER.fullmatch(value):
        return "numeric"
    if re.search(r"\d", value) and MONTH.search(value):
        return "date"
    words = WORD.findall(value)
    content = [w for w in words if w.casefold() not in CONNECTORS]
    if content and all(w[0].isupper() for w in content):
        return "capitalized"
    return "lexical"


def lexical_key(value):
    words = [word for word in WORD.findall(value.casefold()) if word not in CONNECTORS]
    return set(words), "".join(words), "".join(w[0] for w in words), tuple(re.findall(r"\d+", value))


def possible_alias(key, aliases):
    words, joined, initials, digits = key
    for other_words, other_joined, other_initials, other_digits in aliases:
        if words & other_words or joined == other_joined:
            return True
        if len(joined) >= 2 and len(other_joined) >= 2 and (joined == other_initials or other_joined == initials):
            return True
        if digits and digits == other_digits:
            return True
    return False


def choose_foils(tok, document, question):
    match = re.search(passage_pattern(question.gold), document.text, re.I)
    target_text = match.group()
    kind = mention_class(target_text)
    word_count = len(WORD.findall(target_text))
    if not word_count or word_count > 8:
        return None
    aliases = [lexical_key(a) for a in question.aliases]
    accepted = {normalize(a) for a in question.aliases}
    spans = list(WORD.finditer(document.text))
    pool = {}
    for i in range(len(spans)-word_count+1):
        segment = spans[i:i+word_count]
        if any(not document.text[a.end():b.start()].strip(" \t") == "" for a, b in zip(segment, segment[1:])):
            continue
        start, end = segment[0].start(), segment[-1].end()
        candidate = document.text[start:end]
        # Avoid vacuous n-grams and use the capitalization in the visible passage.
        norm = normalize(candidate)
        if norm in accepted or norm in pool or not any(w not in STOP for w in norm.split()):
            continue
        if mention_class(candidate) != kind or contains(question.rendered,candidate):
            continue
        if possible_alias(lexical_key(candidate),aliases):
            continue
        # Do not propose a leading or trailing fragment of a contiguous proper-name run.
        if kind == "capitalized":
            left = spans[i-1] if i else None
            right_index = i + word_count
            right = spans[right_index] if right_index < len(spans) else None
            if left and left.group()[0].isupper() and not document.text[left.end():start].strip(" \t"):
                continue
            if right and right.group()[0].isupper() and not document.text[end:right.start()].strip(" \t"):
                continue
        ids = encode(tok," "+candidate)
        if len(ids) == len(question.target) and ids[0] != question.target[0]:
            pool[norm] = (candidate, ids, start, end)
    chosen, heads = [], {question.target[0]}
    for rival in sorted(pool.values(), key=lambda item:digest("p9-hard-foil\n"+question.id+"\n"+item[0])):
        if rival[1][0] not in heads:
            chosen.append(rival)
            heads.add(rival[1][0])
        if len(chosen) == 3:
            return kind, chosen
    return None


def prior_catalog(tok, private_fixture):
    clusters, families, ids, texts, seen_spans = set(), set(), set(), set(), set()

    def add(row, family, history, suffix):
        clusters.add(row["cluster"])
        families.add(family)
        question = QUESTION.fullmatch(tok.decode(suffix, skip_special_tokens=False))
        if question is None:
            raise ValueError("existing fixture question misses the inherited prompt boundary")
        texts.add(normalize(question.group(1)))
        seen_spans.update(shingles(tok.decode(history, skip_special_tokens=False)))

    for split in private_fixture["train"].values():
        for row in split:
            add(row,row["id"],row["history"],row["futures"]["qa"]["suffix"])
    for split in private_fixture["eval"].values():
        for row in split:
            ids.add(row["id"])
            add(row,row["family"],row["histories"]["correct"],row["suffix"])
    return clusters, families, ids, texts, seen_spans


def supplement(tok, documents, count, existing):
    clusters, families, questions, texts, seen_spans = existing
    result, classes, lengths, foil_offsets = [], Counter(), Counter(), Counter()
    skips = Counter()
    for d in sorted(documents,key=lambda x:digest("p9-hard-document\n"+x.id)):
        if len(result) >= count:
            break
        if d.cluster in clusters or d.id in families:
            skips["document_or_cluster"] += 1
            continue
        lexical_spans = shingles(d.text)
        if seen_spans.intersection(lexical_spans):
            skips["observed_shingle"] += 1
            continue
        for q in sorted(d.questions,key=lambda x:x.id):
            if q.id in questions or normalize(q.rendered) in texts:
                skips["question"] += 1
                continue
            selected = choose_foils(tok,d,q)
            if selected is None:
                skips["insufficient_matched_foils"] += 1
                continue
            kind, rivals = selected
            # The candidate permutation depends on IDs alone, never teacher or student scores.
            labels = [q.gold, *(r[0] for r in rivals)]
            targets = [q.target, *(r[1] for r in rivals)]
            order = sorted(range(4),key=lambda i:digest("p9-hard-answer-position\n"+q.id+"\n"+labels[i]))
            for text, ids, start, end in rivals:
                assert text == d.text[start:end] and len(ids) == len(q.target)
                foil_offsets["first_half" if start < len(d.text)/2 else "second_half"] += 1
            result.append({"id":q.id,"cluster":d.cluster,"family":d.id,"source":d.source,
                           "histories":{"correct":d.history,"none":[]},"suffix":q.suffix,
                           "choices":[targets[i] for i in order],"gold":order.index(0),
                           "aliases":q.aliases,"counterfactual_gold":None,"continuation":d.continuation})
            classes[kind] += 1
            lengths[len(q.target)] += 1
            clusters.add(d.cluster)
            families.add(d.id)
            questions.add(q.id)
            texts.add(normalize(q.rendered))
            seen_spans.update(lexical_spans)
            break
    if len(result)!=count:
        raise ValueError(f"Found {len(result)} of {count} documents with three exact-length matched foils")
    return result, {"items":len(result),"clusters":len({r["cluster"] for r in result}),
                    "target_tokens":dict(sorted(lengths.items())),"answer_and_foil_classes":dict(classes),
                    "verbatim_exact_length_type_matched_foils":3*len(result),"foil_offsets":dict(foil_offsets),
                    "skipped":dict(skips)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("tokenizer","primary","nq","trivia","output","receipt"):
        parser.add_argument(f"--{flag}",type=Path,required=True)
    parser.add_argument("--count",type=int,default=96)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    primary = read_fixture(args.primary)
    blocked = prior_catalog(tokenizer,primary)
    primary_blind = {row["cluster"] for row in primary["eval"]["blind"]}
    rows, stats = [], {}
    for key, source_path in (("naturalquestions_blind",args.nq),("triviaqa_blind",args.trivia)):
        source,_,url,expected = SOURCE_INFO[key]
        if file_digest(source_path)!=expected:
            raise ValueError(f"unexpected input digest for {key}")
        selected, report = supplement(tokenizer,catalog(tokenizer,source_path,source,train=False),args.count,blocked)
        overlap = len({r["cluster"] for r in selected} & primary_blind)
        assert overlap == 0
        rows.extend(selected)
        stats[source] = {**report,"primary_blind_cluster_overlap":overlap,"release":url,"sha256":expected}
    os.umask(0o077)
    with args.output.open("xb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as packed:
        with io.TextIOWrapper(packed,encoding="utf-8") as handle:
            json.dump({"train":{},"eval":{"blind":rows}},handle,separators=(",",":"),ensure_ascii=False)
    receipt = {"sources":stats,"tokenizer_sha256":file_digest(args.tokenizer),
               "primary_fixture_sha256":file_digest(args.primary),"fixture_sha256":file_digest(args.output),
               "primary_blind_clusters":len(primary_blind),"selection_used_model_scores":False,
               "excluded_overlap":"primary observed-prefix 16-word shingles, document and cluster hashes, normalized questions",
               "limitations":"Surface-type heuristics and official plus lexical alias filters. Unlisted semantic aliases or alternate valid answers may remain."}
    with args.receipt.open("x") as handle:
        json.dump(receipt,handle,ensure_ascii=False,indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
