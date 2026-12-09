"""Cross-check reference boundary caches with the installed native Mamba2 engine."""
import argparse
from pathlib import Path

import torch

from .cuda_screen import compare_values, request
from .phase2_state import prepare
from .phase3_profile import model_for
from .phase5_evaluation import emit
from .phase5_native import coordinates
from .phase5_reference import ReferenceMamba, checkpoint
from .phase6_cache import cached_forward


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","ghost","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    native,shape=prepare(args.model)
    weights,count=checkpoint(args.model,"cuda")
    for rank in (128,112):
        order=None if rank==128 else coordinates(args.ghost,rank)
        reference=ReferenceMamba(weights,count,order)
        model=native if rank==128 else model_for(native,shape,None,{},args.ghost,None,"Ghost112")
        ids=(torch.arange(46,device="cuda").reshape(2,23)*37+13)%1009
        split=17
        actual=request(model,ids,split)
        expected_prefill=reference(ids[:,:split])
        _,pref=cached_forward(reference,ids[:,:split])
        decode=[]
        state=pref
        for token in ids[:,split:].T:
            scores,state=cached_forward(reference,token[:,None],state)
            decode.append(scores[:,None])
        expected=(expected_prefill,torch.cat(decode,1),
                  tuple((item.conv,item.state) for item in pref),
                  tuple((item.conv,item.state) for item in state))
        # Native retains a Conv window of length K. The reference carries the K-1
        # preceding activations that are needed to evaluate the next input.
        observed=(*actual[:2],*(tuple((c[...,-r[0].size(-1):],s) for (c,s),r in zip(x,y))
                               for x,y in zip(actual[2:],expected[2:])))
        result=compare_values(observed,expected)
        result["native_conv_cache_bytes"]=sum(p[0].nbytes for p in actual[2])
        result["native_ssm_cache_bytes"]=sum(p[1].nbytes for p in actual[2])
        result["batch"]=len(ids)
        emit(args.output/f"state-{rank}.json",result)


if __name__=="__main__":
    main()
