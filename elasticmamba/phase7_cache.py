"""Clone a causal Mamba2 reference cache across alternative suffixes."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .phase5_reference import recurrence, rms


@dataclass
class Cache:
    conv: torch.Tensor
    state: torch.Tensor


def cached_forward(model, tokens, cache=None, *, choices=None, capture_read=None, states=None, positions=None, bases=None, capture_trace=None):
    """Roll out a suffix with exact Conv history and SSM carry in the inherited coordinates."""
    hidden=model.embedding[tokens]
    updated=[]
    for i,layer in enumerate(model.layers):
        w,n,h=layer.width,layer.rank,layer.heads
        raw=layer.projection(rms(hidden,layer.gamma),"w_in",layer.effective("w_in",2*w))
        z,x,dt=raw.split((w,w+2*n,h),dim=-1)
        weight=layer.effective("w_conv",w)
        past=weight.size(-1)-1
        carry=None if cache is None else cache[i]
        previous=x.new_zeros((len(tokens),w+2*n,past)) if carry is None else carry.conv
        stream=torch.cat((previous,x.transpose(1,2)),dim=-1)
        values=F.silu(F.conv1d(stream,weight,layer.effective("conv_bias",w),groups=w+2*n).transpose(1,2))
        u,b,c=values.split((w,n,n),dim=-1)
        u=u.unflatten(-1,(h,layer.head_dim))
        dt=F.softplus(dt+layer.dt_bias)
        log_a=-dt*layer.a.exp()
        x = u * dt[..., None]
        if capture_read is not None:
            capture_read[i]=c
        if capture_trace is not None:
            capture_trace[i]=(x,b,c,log_a)
        initial=(None if carry is None else carry.state) if states is None else states.get(i,None if carry is None else carry.state)
        if bases is not None:
            q=bases[i]
            b,c=b@q,c@q
        y,final=recurrence(x,b,c,log_a,initial)
        state_updated=Cache(stream[...,-past:].contiguous(),final)
        updated.append(state_updated)
        z_in=(y+u*layer.d.reshape(1,1,h,-1)).flatten(-2)
        hidden=hidden+layer.projection(rms(z_in*F.silu(z),layer.gate_gamma),"w_out",layer.w_out)
    final=hidden[:,-1] if positions is None else hidden[torch.arange(len(hidden),device=tokens.device),positions]
    hidden=rms(final,model.final_gamma)
    if choices is not None:
        scores=torch.einsum("bd,cd->bc",hidden,model.embedding[choices])
    else:
        scores=F.linear(hidden,model.embedding)
    return scores,updated


def clone(cache, batch=1):
    return [Cache(x.conv.expand(batch,-1,-1).clone(),x.state.expand(batch,-1,-1,-1).clone()) for x in cache]
