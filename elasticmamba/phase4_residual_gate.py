"""Repeat the dense residual equivalence test with offline FP64 weight products."""
import argparse
from pathlib import Path

import torch

from .cuda_screen import benchmark, compare_values, request
from .phase2_state import emit, prepare
from .phase4_residual import slice_residual
from .phase4_screen import footprint


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","basis","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--graph",action="store_true")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    base,_=prepare(a.model)
    q=torch.load(a.basis,weights_only=True,map_location="cuda")["pca"]
    ids=torch.arange(17,device="cuda")[None]
    ref=request(base,ids,12)
    for tied in (False,True):
        m=slice_residual(base,q,tied=tied,offline_fp64=True)
        gate=compare_values(request(m,ids,12),ref)
        row={"gate":gate,"bytes":footprint(m),
             "orthogonality":float((q.T.double()@q.double()-torch.eye(len(q),device=q.device)).abs().max())}
        if a.graph and gate["pass"]:
            graph=benchmark(m,torch.arange(24,device="cuda")[None],16,1)
            row["graph_pass"]=graph["graph_pass"]
            row["graph_gate"]=graph["graph_gate"]
        emit(a.output,"Tied" if tied else "Untied",row)


if __name__=="__main__":
    main()
