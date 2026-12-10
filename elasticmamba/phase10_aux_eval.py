"""Evaluate independent functions and continuous dialog on frozen documents."""
import argparse
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase9_eval import greedy, overlap_score, read_fixture, token_probabilities
from .phase9_functional_eval import score, select
from .phase7_native_language import sha256
from .phase10_native import Models


def dialogue_score(model, rows, tok, device, bases, *, generate=True):
    predictions = {}
    for mode in ("independent_question", "gold_prior_dialogue"):
        pairs = []
        for row in rows:
            history = row["history"] + (row["prior"] if mode == "gold_prior_dialogue" else [])
            pairs.append((history + row["suffix"], row["target"]))
        logp = token_probabilities(model, pairs, device, bases=bases)
        predictions[mode] = [{"nll": round(-sum(values) / len(values), 6)} for values in logp]
        if generate:
            text = greedy(model, [prompt for prompt, _ in pairs], tok, device, bases=bases)
            for metrics, answer, row in zip(predictions[mode], text, rows):
                metrics["em"], metrics["f1"] = overlap_score(answer, row["aliases"])
    results = []
    for i, row in enumerate(rows):
        results.append({**{key: row[key] for key in ("id", "cluster", "source", "turn")},
                        "history_tokens": len(row["history"]), "prior_turn_tokens": len(row["prior"]),
                        "scores": {mode: values[i] for mode, values in predictions.items()}})
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "fixture", "basis", "output", "ghost", "order", "plans", "dialogue"):
        parser.add_argument("--" + name, type=Path, required=name not in ("ghost", "order", "plans", "dialogue"))
    parser.add_argument("--evaluate", nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dialogue-only", action="store_true")
    parser.add_argument("--dialogue-no-generation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.dialogue_only and not args.dialogue:
        parser.error("--dialogue-only requires a dialogue fixture")
    cases, skipped = ([], {}) if args.dialogue_only else select(read_fixture(args.fixture), tok, 64)
    dialogue = read_fixture(args.dialogue) if args.dialogue else None
    models = Models(args)
    result = {"functional_fixture_sha256": sha256(args.fixture), "skipped_no_locator": skipped,
              "dialogue_fixture_sha256": sha256(args.dialogue) if args.dialogue else None, "runs": {}}
    for specification in args.evaluate:
        name, layout, adapter_path = specification.split(":", 2)
        model, bases = models.build(layout, train=bool(adapter_path))
        adapter_sha256 = None
        if adapter_path:
            path = Path(adapter_path)
            values = torch.load(path, weights_only=True, map_location="cpu")
            if set(values) != set(dict(model.named_parameters())):
                raise ValueError("adapter keys do not match the physical structure")
            model.load_state_dict(values, strict=False)
            adapter_sha256 = sha256(path)
            for layer in model.layers:
                layer.merge_bc()
        metrics = score(model, cases, tok, args.device, bases=bases, no_passage=True, batch=8) if cases else {}
        if dialogue:
            metrics["dialogue"] = dialogue_score(model, dialogue, tok, args.device, bases,
                                                 generate=not args.dialogue_no_generation)
        result["runs"][name] = {"checkpoint_sha256": adapter_sha256, "layout": layout, **metrics}
        emit(args.output, result)
        del model, bases
        gc.collect()


if __name__ == "__main__":
    main()
