"""Paused Full state baselines on physical GPU and pinned-host storage."""
import argparse
import time
from pathlib import Path

import torch

from .cuda_screen import cache_for, compare_values, snapshot
from .phase2_state import emit, prepare


def pack(cache, strategy):
    stored = {}
    for layer, (conv, state) in cache.key_value_memory_dict.items():
        if strategy == "host":
            host = [torch.empty_like(t, device="cpu", pin_memory=True).copy_(t, non_blocking=True)
                    for t in (conv,state)]
            stored[layer] = host
        else:
            scale = (state.abs().amax(dim=-1, keepdim=True) / 127).clamp_min_(1e-20)
            payload = (state / scale).round().clamp_(-127,127).to(torch.int8)
            stored[layer] = (conv.clone(), payload, scale)
    return stored


def load(stored, cache, strategy):
    for layer, (conv,state) in cache.key_value_memory_dict.items():
        entry = stored[layer]
        conv.copy_(entry[0], non_blocking=True)
        if strategy == "host":
            state.copy_(entry[1], non_blocking=True)
        else:
            state.copy_(entry[1] * entry[2])


def bytes_of(stored):
    return sum(t.untyped_storage().nbytes() for entry in stored.values() for t in entry)


def elapsed(action):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = action()
    torch.cuda.synchronize()
    return result, (time.perf_counter()-start)*1000


def put(model, cache, tokens):
    cache.seqlen_offset = 128
    return torch.cat([model(t[:,None].contiguous(),inference_params=cache).logits for t in tokens.T],dim=1)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model,_ = prepare(args.model)
    ids = torch.arange(136,device="cuda")[None]
    native = cache_for(model,1,136)
    prefill = model(ids[:,:128],inference_params=native).logits
    baseline = snapshot(native)
    decode = put(model,native,ids[:,128:])
    end = snapshot(native)
    for method in ("host","int8"):
        stage = cache_for(model,1,136)
        model(ids[:,:128],inference_params=stage,num_last_tokens=1)
        stored, save_ms = elapsed(lambda: pack(stage,method))
        restored = cache_for(model,1,136)
        _, restore_ms = elapsed(lambda: load(stored,restored,method))
        prefix = snapshot(restored)
        logits = put(model,restored,ids[:,128:])
        gate = compare_values((prefill,logits,prefix,snapshot(restored)),(prefill,decode,baseline,end))
        emit(args.output, method, {"strategy":method,"scope":"one 128/8 request, paused state only",
                                   "packed_bytes":bytes_of(stored),"recurrent_bytes":sum(t.nbytes for pair in baseline for t in pair),
                                   "resident_device":"cpu" if method=="host" else "gpu",
                                   "save_ms":save_ms,"restore_ms":restore_ms,"gate":gate})


if __name__ == "__main__":
    main()
