"""Remove the terminal tied projection approximation with a fully accounted readout."""
import argparse
from pathlib import Path

import torch

from .checkpoint_gate import fp32_distance
from .phase2_benchmark import state_gate
from .phase2_state import emit, prepare
from .phase4_data import SEEDS, memory_bank, new_documents
from .phase4_residual import slice_residual
from .phase4_screen import DISCOVERY, score
from .pilot_data import tokenizer_from


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","basis","tokenizer","books","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    base,_=prepare(a.model)
    q=torch.load(a.basis,weights_only=True,map_location="cuda")["pca"]
    full=slice_residual(base,q,tied=False,offline_fp64=True)
    s,d=base.backbone.layers[0],full.backbone.layers[0]
    stream=base.backbone.embedding(torch.arange(13,device="cuda")[None])
    native=s.mixer(s.norm(stream))
    rotated=d.mixer(d.norm(stream @ q))
    emit(a.output,"single-layer",fp32_distance(rotated,native @ q))
    del full
    tok=tokenizer_from(a.tokenizer)
    docs,_=new_documents(tok,a.books,DISCOVERY,SEEDS["discovery"])
    pairs=list(memory_bank(tok,"discovery",40))
    for width in (704,640):
        model=slice_residual(base,q[:,:width],tied=False,offline_fp64=True)
        row=score(model,docs,pairs)
        row["width"]=width
        row["tied"]=False
        row["gate"]=state_gate(model,torch.arange(17,device="cuda")[None],12)
        emit(a.output,f"PCA{width}Untied",row)


if __name__=="__main__":
    main()
