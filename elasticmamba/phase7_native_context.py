"""Evaluate unrepeated public LAMBADA passages on frozen Phase 7 models."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_confirmation import lambada_cases, lambada_score
from .phase5_evaluation import emit
from .phase7_native_language import restore, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "data", "training", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ghost", type=Path)
    source.add_argument("--bass-order", type=Path)
    parser.add_argument("--device", default="mps")
    a = parser.parse_args()
    torch.set_num_threads(4)
    a.output.mkdir(parents=True, exist_ok=True)
    excluded = set()
    for path in a.exclude:
        entries = json.loads(path.read_text())
        rows = entries.get("lambada", []) if isinstance(entries, dict) else entries
        excluded.update(row.get("document_sha256", row.get("sha256")) for row in rows)
    excluded.discard(None)
    tok = Tokenizer.from_file(str(a.tokenizer))
    previous = a.output / "excluded-hashes.json"
    emit(previous, [{"document_sha256": digest} for digest in sorted(excluded)])
    rows = lambada_cases(tok, a.data, [previous])
    assert not (excluded & {r[1] for r in rows})
    emit(a.output / "metadata.json", {"dataset_sha256": sha256(a.data), "excluded": len(excluded), "fresh": len(rows)})
    for tag, model, checkpoint in restore(a.model, a.ghost, a.bass_order, a.training, a.device):
        result = lambada_score(model, rows, a.device)
        emit(a.output / (tag + ".json"), {"scores": result, "checkpoint_sha256": sha256(checkpoint) if checkpoint else None})


if __name__ == "__main__":
    main()
