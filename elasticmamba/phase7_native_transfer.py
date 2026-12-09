"""Evaluate unseen fact phrasing and consecutive queries on frozen recovery models."""
import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase6_counterfactual import indexed
from .phase6_data import DOMAINS
from .phase7_native_language import restore, sha256


def cases(tok, count=16):
    rng = np.random.default_rng(74969)
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    new_fields = {"color": "paint shade", "number": "assigned room", "relationship": "family contact"}
    for domain, (words, _) in DOMAINS.items():
        field = new_fields[domain]
        options = [enc(" " + word) for word in words]
        assert all(len(option) == 1 for option in options)
        choices = [option[0] for option in options]
        for family in range(count):
            target, other = rng.choice(7, size=2, replace=False)
            keys = rng.choice(130000, size=7, replace=False) + 3100000
            labels = rng.integers(0, 4, size=7)
            labels[target] = family % 4
            labels[other] = (labels[target] + (family % 3) + 1) % 4
            facts = "\n".join(f"The register assigns file {key} a {field} of {words[n]}."
                              for key, n in zip(keys, labels))
            first = f"\nLook up file {keys[other]}. Its {field} was {words[labels[other]]}."
            end = f"\nAccording to the register, file {keys[target]} had which {field}? Response:"
            distractor = " The front desk sorted the forms before the office closed. " * 5
            for kind, extra in (("single-near", ""), ("single-far", distractor),
                                ("multi-near", first), ("multi-far", first + distractor)):
                yield f"{domain}:{family}", kind, torch.tensor(enc(facts + extra + end)), choices, int(labels[target])


@torch.inference_mode()
def score(model, rows, device):
    out = []
    for start in range(0, len(rows), 12):
        group = rows[start:start+12]
        ids, end, choices = indexed([r[2] for r in group], [r[3] for r in group], device)
        logits = model(ids, positions=end, choices=choices)
        for (key, kind, _, _, answer), z in zip(group, logits):
            out.append({"family": key, "condition": kind, "correct": int(z.argmax()) == answer,
                        "nll": float(-z.log_softmax(-1)[answer])})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "training", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--ghost", type=Path)
    source.add_argument("--bass-order", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(a.tokenizer))
    rows = list(cases(tok))
    for tag, model, ckpt in restore(a.model, a.ghost, a.bass_order, a.training, a.device):
        emit(a.output / (tag + ".json"), {"scores": score(model, rows, a.device),
                                         "checkpoint_sha256": sha256(ckpt) if ckpt else None})


if __name__ == "__main__":
    main()
