"""Bounded BF16 diagnostic with the original FP32 numerical gate."""
import argparse
from pathlib import Path

import torch
from mamba_ssm.utils.generation import InferenceParams

from .cuda_screen import compare_values, request, snapshot
from .phase2_state import emit, prepare


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    model, _ = prepare(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    ids = torch.randint(0, model.lm_head.weight.shape[0], (1, 17),
                        generator=torch.Generator().manual_seed(53118)).cuda()
    expected = request(model, ids, 12)
    model.bfloat16()
    for name, ssm_dtype in (("bf16", torch.bfloat16), ("bf16-fp32-ssm", torch.float32)):
        try:
            all_cache = model.allocate_inference_cache(len(ids), ids.shape[1], dtype=torch.bfloat16)
            for index, (conv, ssm) in all_cache.items():
                all_cache[index] = conv, ssm.to(ssm_dtype)
            cache = InferenceParams(max_seqlen=ids.shape[1], max_batch_size=len(ids),
                                    key_value_memory_dict=all_cache)
            prefill = model(ids[:, :12], inference_params=cache).logits.float()
            prefix = tuple(tuple(t.float() for t in pair) for pair in snapshot(cache))
            cache.seqlen_offset = 12
            decode = torch.cat([model(t[:, None], inference_params=cache).logits.float()
                                for t in ids[:, 12:].T], dim=1)
            final = tuple(tuple(t.float() for t in pair) for pair in snapshot(cache))
            emit(args.output, name, compare_values((prefill, decode, prefix, final), expected))
        except (AssertionError, RuntimeError, ValueError) as exc:
            emit(args.output, name, {"pass": False, "error_type": type(exc).__name__,
                                     "error": str(exc).splitlines()[0]})


if __name__ == "__main__":
    main()
