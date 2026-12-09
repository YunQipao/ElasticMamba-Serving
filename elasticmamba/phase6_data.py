"""Synthetic intervention families at fixed token boundaries."""
from dataclasses import dataclass
import numpy as np
import torch

SEEDS = {"train": 63167, "calibration": 63281, "discovery": 63347, "confirmation": 63443, "sequence": 63521, "replication": 63791, "sequence_capable": 63971, "multiread": 64043}
DOMAINS = {
    "color": (("white","yellow","black","green"), "paint color"),
    "number": (("2","5","7","8"), "room number"),
    "relationship": (("uncle","aunt","brother","sister"), "family relation"),
}


@dataclass
class Query:
    name: str
    tokens: torch.Tensor
    choices: tuple
    gold: int
    field: str
    far: bool = False


@dataclass
class Case:
    key: str
    prefix: torch.Tensor
    altered: torch.Tensor
    unchanged_query: Query
    query: Query
    flipped: int
    paraphrase: Query
    alternatives: tuple


def bank(tok, role, count, *, mixed=False):
    rng=np.random.default_rng(SEEDS[role])
    offset=list(SEEDS).index(role)*155000+115000
    def enc(text):
        return tok.encode(text,add_special_tokens=False).ids
    def single(word):
        tokens=enc(" "+word)
        if len(tokens)!=1:
            raise ValueError("answer must be one token")
        return tokens[0]

    if role in ("train","calibration","sequence_capable","multiread"):
        fact="The {field} noted in memo {key} is"
        read="From memo {key}, the {field} was"
        paraphrase="Complete the memo. For memo {key}, the {field} is"
    elif role=="discovery":
        fact="Notebook entry {key} records the {field} as"
        read="For notebook entry {key}, the {field} was"
        paraphrase="Read notebook entry {key}. The {field} is"
    elif role=="replication":
        fact="Archive entry {key} gives its {field} as"
        read="For archive entry {key}, the {field} was"
        paraphrase="Read archive entry {key}. Its {field} is"
    else:
        fact="The {field} in dispatch memo {key} is"
        read="From dispatch memo {key}, the {field} was"
        paraphrase="Look up dispatch memo {key}. The {field} is"

    domains=list(DOMAINS)
    for domain in domains:
        for family in range(count):
            keys=rng.choice(154000,6,replace=False)+offset
            labels=rng.integers(0,4,6)
            pivot=family%3
            labels[pivot]=family%4
            if role in ("sequence","sequence_capable"):
                labels[(pivot+1)%3]=(labels[pivot]+2)%4
            swapped=(int(labels[pivot])+1+(family//4)%3)%4
            if role=="multiread":
                labels[(pivot+1)%3]=next(label for label in range(4)
                                         if label not in (labels[pivot],swapped))
            if mixed:
                kinds=[domains[(domains.index(domain)+i)%3] for i in (0,0,0,1,1,2)]
            else:
                kinds=[domain]*6
            prefix=[]
            altered=[]
            for i,(key,kind) in enumerate(zip(keys,kinds)):
                words,field=DOMAINS[kind]
                intro=enc(fact.format(key=key,field=field))
                suffix=enc(".\n")
                prefix.extend([*intro,single(words[labels[i]]),*suffix])
                changed=swapped if i==pivot else labels[i]
                altered.extend([*intro,single(words[changed]),*suffix])
            near_query=[]
            far_query=[]
            for i,(key,kind) in enumerate(zip(keys,kinds)):
                words,field=DOMAINS[kind]
                opts=tuple(single(v) for v in words)
                q=enc("\n"+read.format(key=key,field=field))
                padding=enc("Routine forms were placed in a different tray. "*4)
                near_query.append(Query(f"fact-{i}",torch.tensor(q),opts,int(labels[i]),kind))
                far_query.append(Query(f"fact-{i}-far",torch.tensor(padding+q),opts,int(labels[i]),kind,True))
            alt=(pivot+1)%3
            target=near_query[pivot]
            words,field=DOMAINS[domain]
            variant=Query("paraphrase",torch.tensor(enc("\n"+paraphrase.format(key=keys[pivot],field=field))),
                          target.choices,target.gold,target.field)
            prefix,altered=torch.tensor(prefix),torch.tensor(altered)
            if int((prefix!=altered).sum())!=1:
                raise AssertionError("counterfactual pair differs at more than one token")
            yield Case(f"{domain}:{family}",prefix,altered,near_query[alt],target,swapped,variant,
                       (near_query[alt],near_query[3],near_query[5],far_query[pivot]))
