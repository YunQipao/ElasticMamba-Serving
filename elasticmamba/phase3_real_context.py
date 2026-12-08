"""Evaluate new official LAMBADA stories excluded from prior project splits."""
import argparse
import json
from pathlib import Path

import torch

from .cuda_lambada import evaluate, prepare as select_rows
from .cuda_screen import hash_file
from .phase2_compact import build_compact
from .phase2_state import emit, prepare
from .pilot_data import tokenizer_from


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model","basis","tokenizer","arrow","legacy","p1","p2","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    tok = tokenizer_from(args.tokenizer)
    exclude = {row.get("document_sha256",row.get("sha256")) for f in (args.p1,args.p2)
               for row in json.loads(f.read_text())}
    rows, _ = select_rows(args.arrow,tok,args.legacy,731913,384)
    selected = [r for r in rows if r[1] not in exclude][:128]
    if len(selected) != 128:
        raise ValueError("insufficient disjoint stories")
    base,_ = prepare(args.model)
    q = torch.load(args.basis,weights_only=True,map_location="cpu")["q_dt"]
    tier = build_compact(base,q,[112]*len(q),share_weights=True)
    emit(args.output,"metadata",{"model":args.model.name,"model_sha256":hash_file(args.model/"pytorch_model.bin"),
                                 "arrow_sha256":hash_file(args.arrow),"excluded_prior_count":len(exclude)})
    for name,m in (("Full",base),("BASS112",tier)):
        emit(args.output,name,evaluate(m,selected))


if __name__ == "__main__":
    main()
