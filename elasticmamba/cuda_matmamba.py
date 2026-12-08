"""Discovery comparator using pinned official MatMamba code and checkpoint."""
import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import torch

from .checkpoint_gate import passes
from .cuda_quality import evaluate
from .cuda_screen import benchmark, hash_file, logits_metrics, request
from .pilot_data import language_inputs, memory_inputs, tokenizer_from


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official-code", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--books", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    package = types.ModuleType("official_matmamba")
    package.__path__ = [str(args.official_code)]
    sys.modules[package.__name__] = package
    loader = importlib.import_module("official_matmamba.mixer_seq_simple").MatMambaLMHeadModel
    model = loader.from_pretrained(str(args.model), device="cuda", dtype=torch.float32).eval()
    tok = tokenizer_from(args.tokenizer)
    language, book_shas = language_inputs(args.books, tok, "discovery", 8, 128)
    memory = list(memory_inputs(tok, "discovery", 32))
    ids = torch.randint(0, tok.get_vocab_size(), (1, 256), generator=torch.Generator().manual_seed(20261208)).cuda()
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"model": args.model.name, "official_code_sha256": hash_file(args.official_code / "mamba2.py"),
                "tokenizer_sha256": hash_file(args.tokenizer), "book_sha256": book_shas,
                "scope": "distinct pretraining/tokenizer; timing is same sequence length"}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    for level in (1, 2):
        for layer in model.backbone.layers:
            mixer = layer.mixer
            mixer.use_mem_eff_path = False
            mixer.chunk_size = 256
            mixer.mixnmatch = True
            mixer.mixnmatch_dims = mixer.d_model // level
        row = {"level": level}
        try:
            pref, decode, _, _ = request(model, ids[:, :13], 8)
            expected = model(ids[:, :13]).logits
            gate = logits_metrics(torch.cat((pref, decode), dim=1), expected)
            row["gate"] = gate
            if passes(gate):
                row["benchmark"] = benchmark(model, ids, 128, 9)
                row["quality"] = evaluate(model, language, memory)
        except (RuntimeError, ValueError, AssertionError, AttributeError) as exc:
            row["error"] = {"type": type(exc).__name__, "message": str(exc).splitlines()[0]}
        (args.output / f"tier-{level}.json").write_text(json.dumps(row, indent=2, allow_nan=False))
        print(f"Finished MatMamba level {level}", flush=True)


if __name__ == "__main__":
    main()
