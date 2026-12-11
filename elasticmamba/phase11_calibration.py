"""Fresh paired synthetic recall over fact load, distance and request lifecycle."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .phase5_evaluation import emit
from .phase7_native_language import sha256
from .phase8_data import Prompt, padded_batch, single
from .phase9_data import digest, encode
from .phase10_native import Models


DOMAINS = (("color", "inventory label color", ("white", "orange", "purple", "black")),
           ("number", "container bin number", ("2", "3", "6", "9")),
           ("relation", "authorized family contact", ("mother", "father", "sister", "brother")))
FILL = "The administrative commentary describes routine filing procedures without updating any record. "


def bank(tok, count):
    rng = np.random.default_rng(1160777)
    result = []
    for i in range(count):
        domain, field, answers = DOMAINS[i % len(DOMAINS)]
        choice_tokens = tuple(single(tok, answer) for answer in answers)
        if None in choice_tokens:
            raise ValueError("synthetic answer options must be single tokens")
        keys = rng.choice(100000, 12, replace=False) + 12_900_000
        values = rng.integers(4, size=12)
        values[0] = (i // 3) % 4
        values[1] = (values[0] + 1 + (i // 12) % 3) % 4
        sentences = [f"Record {key}: the {field} is {answers[value]}."
                     for key, value in zip(keys, values)]
        question = f"\nUsing the records above, give the {field} of record {keys[0]}.\nResponse:"
        prior = f"\nThe {field} of record {keys[1]} is {answers[values[1]]}."
        family = digest(f"phase11-calibration-v1:{i}:{domain}")
        for load in (4, 12):
            facts = "\n".join(sentences[:load])
            for distance, body in (("near", FILL * 10 + "\n" + facts),
                                   ("far", facts + "\n" + FILL * 10)):
                for lifecycle, prefix in (("independent", body), ("sequential_gold", body + prior)):
                    prompt = encode(tok, prefix + question)
                    condition = f"{distance}:{load}:{lifecycle}"
                    result.append(Prompt(family, domain, condition, prompt, choice_tokens, int(values[0])))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "basis", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("ghost", "order", "plans"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--evaluate", nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--independent-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.batch < 1:
        parser.error("threads and batch must be positive")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = Tokenizer.from_file(str(args.tokenizer))
    examples = [item for item in bank(tok, 144)
                if not args.independent_only or item.condition.endswith(":independent")]
    examples.sort(key=lambda item: len(item.ids))
    models = Models(args)
    result = {}
    for spec in args.evaluate:
        name, layout, adapter = spec.split(":", 2)
        model, bases = models.build(layout, train=bool(adapter))
        adapter_sha = None
        if adapter:
            path = Path(adapter)
            values = torch.load(path, weights_only=True, map_location="cpu")
            if set(values) != set(dict(model.named_parameters())):
                raise ValueError("adapter parameter keys do not match")
            model.load_state_dict(values, strict=False)
            adapter_sha = sha256(path)
            for layer in model.layers:
                layer.merge_bc()
        observations = []
        for start in range(0, len(examples), args.batch):
            rows = examples[start:start + args.batch]
            ids, end, choices, _ = padded_batch(rows, args.device)
            logits = model(ids, positions=end, choices=choices, bases=bases)
            for item, label, scores in zip(rows, logits.argmax(-1).tolist(), logits.tolist()):
                gold = item.gold
                margin = scores[gold] - max(v for i, v in enumerate(scores) if i != gold)
                observations.append({"id": item.family, "domain": item.domain,
                                     "condition": item.condition, "tokens": len(item.ids),
                                     "correct": label == gold, "margin": margin})
        result[name] = {"layout": layout, "checkpoint_sha256": adapter_sha, "scores": observations}
        emit(args.output, result)
        del model, bases
        gc.collect()


if __name__ == "__main__":
    main()
