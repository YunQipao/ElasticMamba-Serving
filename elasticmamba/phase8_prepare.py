"""Prepare reproducible private token fixtures from public Phase 8 sources."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .phase5_confirmation import lambada_cases
from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .pilot_data import book_tokens
from .phase8_data import examples, natural, synthetic


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "train", "dev", "books", "lambada", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--qa-history", type=Path, nargs="+", required=True)
    p.add_argument("--lambada-history", type=Path, nargs="+", required=True)
    a = p.parse_args()
    tok = Tokenizer.from_file(str(a.tokenizer))
    train = natural(tok, a.train, a.dev, a.qa_history, "train", 1000)
    discover = natural(tok, a.train, a.dev, a.qa_history, "discover", 24)
    confirm = natural(tok, a.train, a.dev, a.qa_history, "confirm", 96)
    groups = [{d.cluster for d in rows} for rows in (train, discover, confirm)]
    for i,g in enumerate(groups):
        assert not any(g & other for other in groups[i+1:])
    corpus, book_hashes = book_tokens(a.books, tok, "train")
    held = list(synthetic(tok,"held",96))
    transfer = list(synthetic(tok,"confirm",96))
    phases = {}
    for name, candidates in (
        ("seen", (p for f in held for p in examples(tok,f,"fixed",many=False))),
        ("unseen", (p for f in transfer for p in examples(tok,f,"unseen"))),
        ("natural-qa", (p for f in confirm for p in examples(tok,f,"real"))),
        ("discovery-qa", (p for f in discover for p in examples(tok,f,"real"))),
    ):
        phases[name] = [asdict(row) for row in candidates]
    language = [(f.key, f.cluster, f.contexts["real"][:160]) for f in confirm if len(f.contexts["real"])>=96][:64]
    language_discovery = [(f.key, f.cluster, f.contexts["real"][:160]) for f in discover if len(f.contexts["real"])>=96]
    lm_eval = lambada_cases(tok,a.lambada,a.lambada_history,limit=192)
    output = {"squad_train": [asdict(row) for row in train],
              "synth_train":[asdict(row) for row in synthetic(tok,"train",768)],
              "language_train":[np.asarray(ids).tolist() for ids in corpus.values()],
              "language_eval":language,"language_discovery":language_discovery, "prompts":phases,
              "qa_clusters": {f.key:f.cluster for f in (*discover,*confirm)},
              "lambada":lm_eval}
    a.output.mkdir(parents=True,exist_ok=True)
    emit(a.output/"tokens.json",output)
    emit(a.output/"metadata.json",{"train_source_sha256":sha256(a.train),"dev_source_sha256":sha256(a.dev),
        "lambada_source_sha256":sha256(a.lambada),"tokenizer_sha256":sha256(a.tokenizer),
        "book_sha256":book_hashes,"phase8_tokens_sha256":sha256(a.output/"tokens.json"),
        "article_counts":list(map(len,groups)), "paragraph_counts":[len(train),len(discover),len(confirm)],
        "language_documents":len(language),"lambada_documents":len(lm_eval),
        "eval_examples":{name:len(rows) for name,rows in phases.items()}})


if __name__ == "__main__":
    main()
