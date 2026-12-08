"""Single-phase Nsight target for requested HBM/L2 counters."""
import argparse
import json
from pathlib import Path

import torch

from .cuda_screen import cache_for
from .phase2_state import prepare
from .phase3_profile import model_for


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model","basis","plans","packed-source"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--tier",required=True)
    p.add_argument("--phase",choices=("prefill","decode"),required=True)
    args = p.parse_args()
    base,shape = prepare(args.model)
    q = torch.load(args.basis,weights_only=True,map_location="cpu")["q_dt"]
    model = model_for(base,shape,q,json.loads(args.plans.read_text()),None,args.packed_source,args.tier)
    inputs = torch.arange(128,device="cuda")[None].expand(13,-1).contiguous()
    cache = cache_for(model,13,256)
    offset = 128 if args.phase=="decode" else 0
    model(inputs,inference_params=cache,num_last_tokens=1)
    if offset:
        inputs = torch.zeros((13,1),device="cuda",dtype=torch.long)
    cache.seqlen_offset = offset
    model(inputs,inference_params=cache,num_last_tokens=1)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    model(inputs,inference_params=cache,num_last_tokens=1)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
