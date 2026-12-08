"""Long-recall diagnostic for paused INT8 state immediately before resumption."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch

from .cuda_screen import cache_for
from .phase2_state import emit, prepare
from .phase3_long import analyze, make_rows
from .phase3_pause import load, pack
from .pilot_data import tokenizer_from


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model","tokenizer","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    model,_ = prepare(args.model)
    groups = defaultdict(list)
    for row in make_rows(tokenizer_from(args.tokenizer)):
        groups[row[1].numel()].append(row)
    refs, quant = [], []
    for size, rows in sorted(groups.items()):
        for i in range(0,len(rows),16):
            group = rows[i:i+16]
            x = torch.stack([row[1] for row in group]).cuda()
            choices = torch.tensor([row[2] for row in group],device="cuda")
            cached = cache_for(model,len(x),size)
            model(x[:,:-1].contiguous(),inference_params=cached,num_last_tokens=1)
            paused = pack(cached,"int8")
            cached.seqlen_offset = size-1
            expected = model(x[:,-1:].contiguous(),inference_params=cached,num_last_tokens=1).logits
            load(paused,cached,"int8")
            actual = model(x[:,-1:].contiguous(),inference_params=cached,num_last_tokens=1).logits
            for scores,target in ((expected,refs),(actual,quant)):
                prediction = scores[:,0].gather(1,choices).argmax(1).tolist()
                for row,pred in zip(group,prediction):
                    target.append({"id":row[0],"correct":pred==row[3],"prompt_tokens":size})
    emit(args.output,"Full",refs)
    emit(args.output,"Int8Pause",quant)
    emit(args.output,"summary",analyze(refs,quant))


if __name__ == "__main__":
    main()
