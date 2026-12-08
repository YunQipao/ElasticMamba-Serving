"""Official Quamba2 quantized checkpoint compatibility and quality probe."""
import argparse
from pathlib import Path

import torch

from .cuda_screen import hash_file
from .phase2_state import documents, emit, evaluate, recall
from .pilot_data import tokenizer_from


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "books", "index", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    args = p.parse_args()
    from quamba.quamba_mixer_seq import QuambaLMHeadModel

    args.output.mkdir(parents=True, exist_ok=False)
    model = QuambaLMHeadModel.from_pretrained(str(args.model), device="cuda").eval()
    tokens = torch.arange(1, 129, device="cuda")[None]
    prefix = model(tokens, num_last_tokens=1).logits
    greedy = model.generate(tokens, max_length=136, top_k=1, return_dict_in_generate=True,
                            output_scores=True, cg=False)
    if len(greedy.scores) != 8 or not (torch.isfinite(prefix).all() and
                                       all(torch.isfinite(t).all() for t in greedy.scores)):
        raise ValueError("Quamba quantized request did not produce eight finite decode steps")
    storages = {}
    for tensor in (*model.parameters(), *model.buffers()):
        st = tensor.untyped_storage()
        storages[st.data_ptr()] = st.nbytes()
    emit(args.output, "smoke", {"scope": "official W4A16 130M eager prefill/decode viability",
         "weights": hash_file(args.model / "pytorch_model.bin"), "model_bytes": sum(storages.values()),
         "decode_tokens": len(greedy.scores), "torch": str(torch.__version__),
         "cuda_runtime": torch.version.cuda})
    tok = tokenizer_from(args.tokenizer)
    docs, provenance = documents(tok, args.books, args.index)
    result = evaluate(model, docs, list(recall(tok)), cached=False)
    result["documents"] = provenance
    emit(args.output, "Quamba2", result)


if __name__ == "__main__":
    main()
