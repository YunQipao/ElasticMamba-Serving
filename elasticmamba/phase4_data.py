"""Disjoint Phase 4 evaluation roles with fixed seeds and new retrieval templates."""
import hashlib
import re

import numpy as np
import torch


SEEDS = {"calibration": 420341, "discovery": 420913, "confirmation": 421609, "training": 422173, "million_confirmation": 427617}
DOMAINS = {
    "color": (("white", "yellow", "black", "green"), "paint color"),
    "number": (("2", "5", "7", "8"), "room number"),
    "relationship": (("uncle", "aunt", "brother", "sister"), "family relation"),
}


def new_documents(tok, directory, book_ids, seed, length=256):
    rng = np.random.default_rng(seed)
    rows, metadata = [], []
    for book in book_ids:
        raw = (directory / f"{book}.txt").read_bytes()
        text = raw.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
        start_marker = list(re.finditer(r"(?m)^\*\*\* START OF [^\n]+\*\*\*.*$", text))
        end_marker = re.search(r"(?m)^\*\*\* END OF [^\n]+\*\*\*.*$", text)
        if not start_marker or end_marker is None or start_marker[-1].end() >= end_marker.start():
            raise ValueError(f"unexpected Gutenberg format for {book}")
        body = re.sub(r"\s+", " ", text[start_marker[-1].end():end_marker.start()]).strip()
        ids = tok.encode(body, add_special_tokens=False).ids
        start = int(rng.integers(768, len(ids) - 768 - length))
        rows.append((str(book), torch.tensor(ids[start:start+length])))
        metadata.append({"id": book, "offset": start, "sha256": hashlib.sha256(raw).hexdigest()})
    return rows, metadata


def memory_bank(tok, role, n):
    rng = np.random.default_rng(SEEDS[role])
    for domain, (labels, field) in DOMAINS.items():
        options = [tok.encode(" "+x, add_special_tokens=False).ids for x in labels]
        if any(len(row) != 1 for row in options):
            raise ValueError(f"choices must be single tokens for {domain}")
        for i in range(n):
            keys = rng.choice(880000, (6, 12)[(i//4) % 2], replace=False) + 100000
            values = rng.integers(0, 4, len(keys))
            gold = i % 4
            values[0] = gold
            if role == "million_confirmation":
                if (i // 8) % 2:
                    facts = [f"Notebook entry {k} records {labels[j]} as its {field}." for k, j in zip(keys, values)]
                    query = f"\nFor notebook entry {keys[0]}, give the {field}. Answer:"
                else:
                    facts = [f"The {field} noted in memo {k} is {labels[j]}." for k, j in zip(keys, values)]
                    query = f"\nFrom memo {keys[0]}, the {field} was"
            elif role == "confirmation" and (i // 8) % 2:
                facts = [f"Record {k} has {field} set to {labels[j]}." for k, j in zip(keys, values)]
                query = f"\nComplete the lookup. The {field} for record {keys[0]} is"
            else:
                facts = [f"Registry item {k} | {field}: {labels[j]}." for k, j in zip(keys, values)]
                query = f"\nQuery: retrieve the {field} for item {keys[0]}.\nResult:"
            for distance, spacing in (("near", 0), ("far", 24)):
                text = "\n".join(facts) + "\n" + "Routine documents await processing in the office. " * spacing + query
                ids = tok.encode(text, add_special_tokens=False).ids
                yield f"{domain}:{i}:{distance}", torch.tensor(ids), [v[0] for v in options], gold
