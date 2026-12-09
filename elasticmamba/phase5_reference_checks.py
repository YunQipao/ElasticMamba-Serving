"""Check the chunked reference and the causal state-erasure equation."""
import json

import torch

from .phase5_reference import Trace, recurrence
from .phase5_future import erasure, state_at


def main():
    gen=torch.Generator().manual_seed(52808)
    b,t,h,p,n=2,41,3,4,7
    def random(*shape):
        return torch.randn(*shape,generator=gen,dtype=torch.float64)
    x,write,read,log_a=random(b,t,h,p),random(b,t,n),random(b,t,n),-random(b,t,h).abs()
    out,end=recurrence(x,write,read,log_a,chunk=8)
    running=torch.zeros_like(end)
    outputs=[]
    erased=[]
    mask=torch.tensor([[1,0,1,0,0,1,0],[0,1,0,1,1,0,1]],dtype=x.dtype)
    cut=13
    altered=running
    for token in range(t):
        if token==cut:
            torch.testing.assert_close(running,state_at(Trace(x,write,read,log_a,x,x),cut))
            altered=running*(1-mask[:,None,None,:])
        exp_a=log_a[:,token].exp()[...,None,None]
        innovation=x[:,token][...,None]*write[:,token][:,None,None,:]
        running=running*exp_a+innovation
        altered=altered*exp_a+innovation
        outputs.append((running*read[:,token][:,None,None,:]).sum(-1))
        erased.append((altered*read[:,token][:,None,None,:]).sum(-1))
    delta=erasure(Trace(x,write,read,log_a,x,x),cut,mask)
    err={"chunk_output_max_abs":float((out-torch.stack(outputs,1)).abs().max()),
         "chunk_end_max_abs":float((end-running).abs().max()),
         "erasure_equation_max_abs":float((out+delta-torch.stack(erased,1)).abs().max()),
         "prefix_invariance_max_abs":float(delta[:,:cut].abs().max())}
    if max(err.values())>1e-11:
        raise AssertionError(err)
    print(json.dumps(err,indent=2))

if __name__=="__main__":
    main()
