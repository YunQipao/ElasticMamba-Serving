"""The full-rank grouped rotation and its Graph/eager checks."""
import argparse
from pathlib import Path

import torch

from .cuda_screen import benchmark, compare_values, request
from .phase2_state import emit, prepare
from .phase4_fused_projection import fused_model
from .phase4_state import grouped_model


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","bases","output"):
        p.add_argument(f"--{key}",type=Path,required=True)
    a=p.parse_args()
    base,_=prepare(a.model)
    bases=torch.load(a.bases,weights_only=True,map_location="cuda")["Block16LM"]
    a.output.mkdir(parents=True,exist_ok=False)
    ids=torch.arange(24,device="cuda")[None]
    expected=request(base,ids[:,:17],12)
    bases_dense=[torch.block_diag(*v) for v in bases]
    projected=lambda state:[(a,b@q) for (a,b),q in zip(state,bases_dense)]
    expected=(expected[0],expected[1],projected(expected[2]),projected(expected[3]))
    for name,builder in (("grouped",grouped_model),("fused",fused_model)):
        m=builder(base,bases,128)
        gate=compare_values(request(m,ids[:,:17],12),expected)
        row={"gate":gate}
        if gate["pass"]:
            result=benchmark(m,ids,16,1)
            row.update({"graph_pass":result["graph_pass"],"graph_gate":result["graph_gate"]})
        emit(a.output,name,row)


if __name__=="__main__":
    main()
