"""Immutable content splits and controlled Phase 8 prompts."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np
import torch

from .phase7_geometry import natural as phase7_natural

FIELDS = (
    ("color", "paint color", ("white", "yellow", "black", "green")),
    ("number", "room number", ("2", "5", "7", "8")),
    ("relationship", "family relation", ("uncle", "aunt", "brother", "sister")),
)
TRANSFER = (
    ("color", "badge shade", ("red", "blue", "brown", "gray")),
    ("number", "assigned aisle", ("1", "3", "6", "9")),
    ("relationship", "emergency contact", ("father", "mother", "daughter", "son")),
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def encode(tok, text):
    return tuple(tok.encode(text, add_special_tokens=False).ids)


def single(tok, value):
    ids = encode(tok, " " + value)
    return ids[0] if len(ids) == 1 else None


@dataclass(frozen=True)
class Prompt:
    family: str
    domain: str
    condition: str
    ids: tuple
    choices: tuple
    gold: int


@dataclass(frozen=True)
class Family:
    key: str
    cluster: str
    domain: str
    contexts: dict
    queries: tuple
    choices: tuple
    golds: tuple


def synthetic(tok, role, n):
    codes = {"train": 82103, "discover": 82309, "confirm": 82433, "geometry": 82651,
             "compression": 82919, "calibration": 82973, "held": 83071}
    rng = np.random.default_rng(codes[role])
    base = 4_000_000 + list(codes).index(role) * 140_000
    for i in range(n):
        domain, field, words = (TRANSFER if role == "confirm" else FIELDS)[i % 3]
        keys = rng.choice(120000, 6 + (i % 2) * 3, replace=False) + base
        values = rng.integers(4, size=len(keys))
        values[0] = values[1] = (i // 3) % 4
        values[2] = (values[0] + 1 + (i // 12) % 3) % 4
        choices = tuple(int(x) for x in rng.permutation([single(tok, word) for word in words]))
        facts = list(zip(keys, (words[v] for v in values)))
        fixed = "\n".join(f"The {field} in dispatch memo {key} is {word}." for key, word in facts)
        table = "\n".join(f"{key} | {field} | {word}" for key, word in facts)
        prose_templates = (
            "As staff wrote up case {key}, they recorded {word} as its {field}.",
            "The clerk checked case {key} and added that its {field} was {word}.",
            "When file {key} was reviewed, {word} appeared next to its {field}.",
        )
        prose = " ".join(prose_templates[j % 3].format(key=key, word=word, field=field)
                         for j, (key, word) in enumerate(facts))
        contexts = {"fixed": encode(tok, fixed), "table": encode(tok, table), "narrative": encode(tok, prose)}
        if role == "confirm":
            text = " ".join(f"During the intake for slip {key}, the entry for {field} read {word}."
                            for key, word in facts)
            contexts["unseen"] = encode(tok, text)
            phrase = lambda key: f"What did slip {key} show for its {field}?"
            paraphrase = f"Give the entry listed under the {field} on slip {keys[0]}."
        else:
            phrase = lambda key: f"What is the {field} for record {key}?"
            paraphrase = f"Which value does record {keys[0]} give as its {field}?"
        q = tuple(encode(tok, f"\nQuestion: {phrase(k)}\nAnswer:") for k in keys[:3])
        reword = encode(tok, f"\nQuestion: {paraphrase}\nAnswer:")
        fixedq = tuple(encode(tok, f"\nFrom dispatch memo {k}, the {field} was") for k in keys[:3])
        q = (*q, reword, *fixedq)
        gold = tuple(choices.index(single(tok, word)) for _, word in facts[:3])
        key = f"{role}:{i:04d}"
        yield Family(key, key, domain, contexts, q, choices, gold)


def historical_squad(tok, dev, reviews):
    paths = [json.loads(p.read_text()).get("real_qa", []) for p in reviews]
    excluded = {r["id"] for rows in paths for r in rows}
    if not excluded:
        raise ValueError("historical SQuAD exclusions are empty")
    prior_context = {tuple(p.tolist()) for _,p,_,_,_ in phase7_natural(tok, dev, 40, excluded)}
    return excluded, prior_context


def natural(tok, train, dev, reviews, role, limit):
    excluded, prior_context = historical_squad(tok, dev, reviews) if reviews else (set(), set())
    source = train if role == "train" else dev
    root = json.loads(source.read_text())
    rng = np.random.default_rng(83181)
    option_pool = []
    for word in ("water","time","France","music","London","German","white","1971","energy",
                 "America","eight","green","great","Mexico","1975","Asia","law","science"):
        t = single(tok, word)
        if t is not None:
            option_pool.append(t)
    rows = []
    for article in root["data"]:
        label = digest(article["title"])
        shard = int(label[:8],16) % 10
        split = "discover" if shard < 2 else "geometry" if shard < 5 else "confirm"
        if role not in ("train", "external") and role != split:
            continue
        for paragraph in article["paragraphs"]:
            body = paragraph["context"]
            context = encode(tok, "Passage: " + body)
            upper = 420 if role=="external" else 318
            if not 40 <= len(context) <= upper or context in prior_context:
                continue
            if any(q["id"] in excluded for q in paragraph["qas"]):
                continue
            entries = []
            for question in paragraph["qas"]:
                values = Counter(a["text"].strip() for a in question["answers"])
                if not values:
                    continue
                answer, votes = values.most_common(1)[0]
                if votes <= sum(values.values()) / 2:
                    continue
                word = single(tok, answer)
                admissible = re.fullmatch(r"[A-Za-z0-9]+", answer)
                if role == "external":
                    span = encode(tok, " " + answer)
                    word = span[0] if span else None
                    admissible = re.match(r"^[A-Za-z0-9]", answer) and answer != "CANNOTANSWER"
                if word is not None and admissible:
                    q = question["question"].strip()
                    # Avoid explicit answer mentions, including within distractor variants.
                    if not re.search(r"\b"+re.escape(answer)+r"\b", q, flags=re.I):
                        entries.append((q, answer, word))
            if len({x[2] for x in entries}) < 2:
                continue
            first = entries[0]
            other = next(x for x in entries if x[2] != first[2])
            same = next((x for x in entries[1:] if x[2] == first[2] and x[0] != first[0]), None)
            used = {first[2], other[2]}
            extras = list(dict.fromkeys(x for x in [*(e[2] for e in entries), *option_pool] if x not in used))
            choices = tuple(int(x) for x in rng.permutation([first[2],other[2],*extras[:2]]))
            selected = [first, same or first, other]
            asks = tuple(encode(tok, f"\nQuestion: {x[0]}\nAnswer:") for x in selected)
            reword = encode(tok, f"\nUsing the text, answer this: {first[0]}\nAnswer:")
            # Matched query/answer payload in both constructed forms. The real
            # paragraph contains additional information and has separate scope.
            notes = list(dict.fromkeys((q, a) for q, a, _ in entries[:6]))
            table = "\n".join(f"{q} | {a}" for q,a in notes)
            prose = " ".join(f"The editor asked, “{q}” The recorded reply was {a}." for q,a in notes)
            contexts = {"real": context, "table": encode(tok, table), "narrative": encode(tok, prose)}
            if same is not None:
                contexts["distinct_same_answer"] = ()
            # Single-token continuation and context reconstruction positions.
            raw = encode(tok, body)
            continuation = raw[:len(raw)//2+1]
            start = len(raw)//3
            reconstruction = raw[max(0,start-15):start+2]
            contexts["continuation"] = continuation
            contexts["reconstruction"] = (*context, *encode(tok, "\nQuote the text: "), *reconstruction)
            key = digest(body)
            rows.append(Family(key,label,"natural",contexts,(*asks,reword),choices,
                               tuple(choices.index(x[2]) for x in selected)))
    rows.sort(key=lambda r:r.key)
    if len(rows) < limit:
        raise ValueError(f"{role}: only {len(rows)} independent paragraphs, expected {limit}")
    return rows[:limit]


def examples(tok, family, style, *, many=True):
    key, domain, choices = family.key, family.domain, tuple(family.choices)
    newlines = encode(tok,"\n")
    prefix = tuple(family.contexts[style])
    questions = tuple(tuple(x) for x in family.queries)
    if style == "fixed":
        questions = (*questions[4:7], questions[4])
    distractor = encode(tok, " The staff set aside some documents before continuing. " * 5)
    first_answer = choices[family.golds[2]]
    assert first_answer != choices[family.golds[0]]
    for condition, history, q in (("near", prefix, 0), ("far", prefix+distractor, 0),
                                   ("paraphrase",prefix,3),("multi",prefix+questions[2]+(first_answer,)+newlines,0)):
        if (condition in ("multi","paraphrase")) and not many:
            continue
        yield Prompt(key,domain,condition,history+questions[q],choices,family.golds[0])


def padded_batch(prompts, device, pad=0):
    length = max(len(p.ids) for p in prompts)
    ids = torch.tensor([tuple(p.ids)+(pad,)*(length-len(p.ids)) for p in prompts], device=device)
    end = torch.tensor([len(p.ids)-1 for p in prompts], device=device)
    choices = torch.tensor([p.choices for p in prompts], device=device)
    gold = torch.tensor([p.gold for p in prompts], device=device)
    return ids,end,choices,gold
