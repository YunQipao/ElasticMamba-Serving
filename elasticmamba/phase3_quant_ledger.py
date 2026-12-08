"""Account official Quamba2 tensor formats and effective eager/Graph cache storage."""
import argparse
from collections import Counter
from pathlib import Path

import torch
from mamba_ssm.utils.generation import InferenceParams

from .cuda_screen import hash_file
from .phase2_state import emit


def ledger(cache):
    conv, state = Counter(), Counter()
    for c, s in cache.values():
        conv[str(c.dtype)] += c.untyped_storage().nbytes()
        state[str(s.dtype)] += s.untyped_storage().nbytes()
    return {"conv_by_dtype_bytes": dict(conv), "ssm_by_dtype_bytes": dict(state)}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    from quamba.quamba_mixer_seq import QuambaLMHeadModel

    args.output.mkdir(parents=True, exist_ok=True)
    model = QuambaLMHeadModel.from_pretrained(str(args.model), device="cuda").eval()
    unique, weights = set(), Counter()
    for tensor in (*model.parameters(), *model.buffers()):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in unique:
            unique.add(storage.data_ptr())
            weights[str(tensor.dtype)] += storage.nbytes()
    graph = model.allocate_inference_cache(1, 136)
    data = {"weights_by_dtype_bytes": dict(weights), "graph_api_batch1": ledger(graph),
            "checkpoint_sha256": hash_file(args.model/"pytorch_model.bin")}
    emit(args.output, args.name, data)
    ctx = InferenceParams(max_seqlen=136, max_batch_size=1)
    tokens = torch.arange(1,129,device="cuda")[None]
    output = model(tokens,inference_params=ctx,num_last_tokens=1).logits
    torch.cuda.synchronize()
    data["eager_batch1"] = ledger(ctx.key_value_memory_dict)
    data["finite_prefill"] = bool(torch.isfinite(output).all().item())
    emit(args.output, args.name, data)


if __name__ == "__main__":
    main()
