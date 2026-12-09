"""Paired fact families with role-specific split, query templates and distances."""
from dataclasses import dataclass

import numpy as np
import torch

ROLES = {"train": 52001, "calibration": 52002, "discovery": 52003, "confirmation": 52004}
DOMAINS = {
    "color": (("purple", "orange", "blue", "white"), "label color"),
    "number": (("3", "4", "6", "9"), "shelf number"),
    "relationship": (("father", "mother", "brother", "sister"), "family contact"),
}


@dataclass
class Example:
    key: str
    ids: torch.Tensor
    options: tuple
    targets: tuple
    ends: tuple
    cutoff: int
    writes: tuple
    count: int


def facts(tok, role, families, *, multi=False, offsets=("near", "far")):
    rng = np.random.default_rng(ROLES[role])
    band = tuple(ROLES).index(role) * 19000 + 11000
    templates = {
        "train": ("Inventory card {key} records the {field}:", "Inventory card {key}, {field}:"),
        "calibration": ("Dispatch {key} identifies the {field} as", "In dispatch {key}, the {field} is"),
        "discovery": ("Slip {key}. The {field} is", "Find slip {key}. Its {field} is"),
        "confirmation": ("Case file {key} states that the {field} is", "What is the {field} in case file {key}? Answer:"),
    }
    statement, question = templates[role]
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids
    for domain, (labels, field) in DOMAINS.items():
        options = [encode(" "+label) for label in labels]
        if any(len(row) != 1 for row in options):
            raise ValueError(f"non-atomic choices for {domain}")
        tokens = tuple(row[0] for row in options)
        for family in range(families):
            count = (6, 12)[(family//4) % 2]
            ids = rng.choice(19000, count, replace=False) + band
            values = rng.integers(0, 4, count)
            target = family % count
            alt = (target+count//2) % count
            values[target], values[alt] = family % 4, (family+1) % 4
            prefix = []
            writes = []
            for key,value in zip(ids, values):
                prefix.extend(encode(statement.format(key=key, field=field)+f" {labels[value]}.\n"))
                writes.append(len(prefix)-1)
            order = (target, alt) if (family//8)%2 == 0 else (alt, target)
            for distance in offsets:
                padding = [] if distance == "near" else encode(
                    "Many unrelated crates were counted and entered into the ledger. "*14)
                prompt = prefix + padding
                ends, correct, positions = [], [], []
                for index in (order if multi else (target,)):
                    prompt.extend(encode(question.format(key=ids[index], field=field)))
                    ends.append(len(prompt)-1)
                    correct.append(int(values[index]))
                    positions.append(writes[index])
                    prompt.extend((tokens[values[index]], *encode("\n")))
                yield Example(f"{domain}:{family}:{distance}", torch.tensor(prompt[:ends[-1]+1]),
                              tokens, tuple(correct), tuple(ends), len(prefix), tuple(positions), count)


def capability_facts(tok, families):
    """Fresh facts in established Phase 4 prompt formats, a separate ability control."""
    from .phase4_data import DOMAINS as established

    encode=lambda text:tok.encode(text,add_special_tokens=False).ids
    rng=np.random.default_rng(52097)
    for domain,(labels,field) in established.items():
        choices=tuple(encode(" "+word)[0] for word in labels)
        for i in range(families):
            count=(6,12)[(i//4)%2]
            ids=rng.choice(220000,count,replace=False)+701000
            values=rng.integers(0,4,count)
            values[0]=i%4
            if (i//8)%2:
                lines=[f"Notebook entry {k} records {labels[j]} as its {field}." for k,j in zip(ids,values)]
                question=f"\nFor notebook entry {ids[0]}, give the {field}. Answer:"
            else:
                lines=[f"The {field} noted in memo {k} is {labels[j]}." for k,j in zip(ids,values)]
                question=f"\nFrom memo {ids[0]}, the {field} was"
            prefix="\n".join(lines)+"\n"
            cut=len(encode(prefix))
            for distance,spacing in (("near",0),("far",24)):
                prompt=prefix+"Routine documents await processing in the office. "*spacing+question
                tokens=torch.tensor(encode(prompt))
                yield Example(f"{domain}:{i}:{distance}",tokens,choices,(int(values[0]),),
                              (len(tokens)-1,),cut,(),count)
