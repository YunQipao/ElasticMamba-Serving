"""Score frozen Phase 7 recovery checkpoints on separate language documents."""
import argparse
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase4_data import new_documents
from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba, checkpoint
from .phase6_counterfactual import evaluate
from .phase7_native import adapt


BOOK_IDS = (174, 84, 2781, 1874, 121, 103)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(model_path, ghost, bass_order, training, device, selected=None):
    if ghost:
        orders = coordinates(ghost, 112)
        full_orders = [rows + sorted(set(range(128)) - set(rows)) for rows in orders]
    else:
        source = torch.load(bass_order, weights_only=True, map_location="cpu")
        full_orders = [(q.square() * value.clamp_min(0)).sum(-1).argsort(descending=True).tolist()
                       for q, value in zip(source["q_dt"], source["singular_values_dt"])]
        orders = [rows[:112] for rows in full_orders]
    weights, count = checkpoint(model_path, device)
    checkpoints = sorted(training.glob("*.pt"))
    for name, source in [("Full", None), ("Ghost", None), *[(p.stem, p) for p in checkpoints]]:
        if selected is not None and name not in selected:
            continue
        rank = 128 if name == "Full" or name.startswith("full-adapt") else 112
        indices = full_orders if rank == 128 else orders
        model = ReferenceMamba(weights, count, None if name == "Full" else indices)
        if source:
            adapt(model)
            parameters = torch.load(source, weights_only=True, map_location=device)
            actual = dict(model.named_parameters())
            if actual.keys() != parameters.keys():
                raise ValueError("checkpoint parameter layout differs")
            with torch.no_grad():
                for key, parameter in actual.items():
                    parameter.copy_(parameters[key])
            for layer in model.layers:
                layer.merge_bc()
        yield name, model, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "books", "training", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--ghost", type=Path)
    source_group.add_argument("--bass-order", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    docs, books = new_documents(tok, args.books, BOOK_IDS, 73991, length=128)
    emit(args.output / "metadata.json", {"books": books, "seed": 73991})
    for name, model, source in restore(args.model, args.ghost, args.bass_order, args.training, args.device):
        result = evaluate(model, [], docs, args.device)
        emit(args.output / (name + ".json"), {
            "language": result["language"],
            "checkpoint_sha256": sha256(source) if source else None,
        })


if __name__ == "__main__":
    main()
