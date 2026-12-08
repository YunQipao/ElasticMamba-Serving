"""Construct disjoint discovery inputs from public books and synthetic instances."""
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

BOOKS = {
    "calibration": (11, 84, 174),
    "discovery": (98, 345, 408, 1260),
    "train": (1661, 2701, 46, 1342, 219),
}
SEEDS = {"calibration": 40317, "discovery": 63128, "train": 90113}


def book_tokens(directory, tokenizer, split):
    datasets, hashes = {}, {}
    for book in BOOKS[split]:
        raw = (Path(directory) / f"{book}.txt").read_bytes()
        hashes[str(book)] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        match = re.search(r"(?m)^\*\*\* START OF .+\*\*\*\s*\n", text)
        end = re.search(r"(?m)^\*\*\* END OF .+\*\*\*\s*", text)
        if match is None or end is None or end.start() <= match.end():
            raise ValueError(f"Gutenberg delimiters missing for book {book}")
        book_text = re.sub(r"\s+", " ", text[match.end():end.start()])
        datasets[book] = np.array(tokenizer.encode(book_text, add_special_tokens=False).ids)
    return datasets, hashes


def language_inputs(directory, tokenizer, split, per_book, length):
    corpus, hashes = book_tokens(directory, tokenizer, split)
    rng = np.random.default_rng(SEEDS[split])
    rows = []
    for book, tokens in corpus.items():
        offsets = np.arange(len(tokens) // length) * length
        for start in rng.choice(offsets, size=per_book, replace=False):
            rows.append((f"{book}:{int(start)}", torch.as_tensor(tokens[start:start+length], dtype=torch.long)))
    return rows, hashes


def memory_inputs(tokenizer, split, count):
    rng = np.random.default_rng(SEEDS[split])
    domains = (
        ("color", ("red", "blue", "green", "black"), "badge", "color"),
        ("number", ("4", "7", "2", "9"), "locker", "number"),
        ("relationship", ("sister", "brother", "father", "mother"), "contact", "relation"),
    )
    for name, labels, subject, ask in domains:
        options = [tokenizer.encode(" " + text, add_special_tokens=False).ids for text in labels]
        if any(len(ids) != 1 for ids in options):
            raise ValueError(f"expected single-token answer options for {name}")
        options = [ids[0] for ids in options]
        for i in range(count):
            serials = rng.choice(np.arange(1100, 9900), 9, replace=False)
            facts = rng.integers(0, len(labels), size=len(serials))
            marker = split.upper()
            target = int(rng.integers(0, 3))
            if i % 2:
                body = "\n".join(f"{marker} case {serial}: The {subject} {ask} is {labels[label]}."
                                 for serial, label in zip(serials, facts))
                question = f"\nQuestion: What {ask} was recorded for {marker} case {serials[target]}?\nAnswer:"
            else:
                body = " ".join(f"For entry {marker}-{serial}, the {ask} of the {subject} was {labels[label]}."
                                for serial, label in zip(serials, facts))
                question = f"\nIn entry {marker}-{serials[target]}, the {subject} {ask} was"
            encoded = tokenizer.encode(body + question, add_special_tokens=False).ids
            yield f"{name}:{i}", torch.tensor(encoded), options, int(facts[target])


def tokenizer_from(path):
    return Tokenizer.from_file(str(path))
