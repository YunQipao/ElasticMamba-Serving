"""Isolated numerical control for an adapted upstream standard output-only path."""
import torch
import time
from .phase15_binding import setup,save
from .checkpoint_gate import fp32_distance,passes


def buffers(s,groups):
    b,h,d,n=s.shape
    return (s.new_zeros(b,h,16,d,dtype=torch.float32),s.new_zeros(b,h,16,dtype=torch.float32),
            s.new_zeros(b,groups,16,n,dtype=torch.float32),s.new_zeros(b,groups,16,dtype=torch.float32),
            s.new_zeros(b,dtype=torch.int32))


def update(s,x,dt,A,B,C,D,bias,buf):
    from rp import selective_state_update_replayssm_output_only
    xh,dh,bh,bc,pos=buf
    out=torch.empty_like(x)
    d,n=s.shape[-2:]
    selective_state_update_replayssm_output_only(s,x,dt[:,:,None].expand(-1,-1,d),
        A[:,None,None].expand(-1,d,n),B,C,D[:,None].expand(-1,d),
        bias[:,None].expand(-1,d),dt_softplus=True,x_cache=xh,dt_cache=dh,B_cache=bh,
        bc_pre=bc,write_pos=pos,is_flush=(pos==15),out=out)
    pos.add_(1).remainder_(16)
    return out


@torch.inference_mode()
def main():
    a=setup()
    tic=time.monotonic()
    r=lambda *dims:torch.randn(*dims,device='cuda')
    s=r(4,32,64,128)
    S=s.clone()
    buf=buffers(s,1)
    A=-r(32).exp()
    D=r(32)
    bias=r(32)-3
    rows=[]
    for j in range(48):
        x,dt,B,C=r(4,32,64),r(4,32),r(4,1,128),r(4,1,128)
        o=update(s,x,dt,A,B,C,D,bias,buf)
        delta=torch.nn.functional.softplus(dt+bias)[:,:,None,None]
        S=S*(delta*A[None,:,None,None]).exp()+x[...,None]*delta*B[:,:,None,:]
        ref=(S*C[:,:,None,:]).sum(-1)+x*D[None,:,None]
        dist=[fp32_distance(o,ref)]
        if j%16==15:
            dist.append(fp32_distance(s,S))
        rows.append([dict(ok=passes(u),**u) for u in dist])
    save(a,tic,dict(checks=rows))


if __name__=='__main__':
    main()
