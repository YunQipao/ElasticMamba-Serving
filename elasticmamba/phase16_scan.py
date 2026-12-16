"""Batched, forced suffixes only. SRAM rounding simulation, no throughput claims."""
import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .phase16_run import inputs, sizes
from .phase15_binding import setup, save, load, CachedTokenizer
from .phase16_core import Engine, slots, costs, convtype, unpack
from .phase7_cache import cached_forward, Cache
from .phase5_reference import rms
from .checkpoint_gate import passes, fp32_distance


@triton.jit
def scan(S,X,B,C,A,Y,END,T:tl.constexpr,H:tl.constexpr,P:tl.constexpr,N:tl.constexpr,
         D:tl.constexpr,M:tl.constexpr,K:tl.constexpr):
    bh=tl.program_id(0)
    batch=bh//H
    row=tl.program_id(1)*M+tl.arange(0,M)
    col=tl.arange(0,D)
    loc=(bh*P+row[:,None])*N+col[None,:]
    s=tl.load(S+loc,col[None,:]<N,0.)
    for t in range(T):
        h=(batch*T+t)*H+bh%H
        k=(batch*T+t)*N+col
        x=tl.load(X+h*P+row)
        b=tl.load(B+k,col<N,0.)
        c=tl.load(C+k,col<N,0.)
        s=s*tl.load(A+h)+x[:,None]*b[None,:]
        tl.store(Y+h*P+row,tl.sum(s*c[None,:],1))
        if K==1:
            s=s.to(tl.float16).to(tl.float32)
        if K==2:
            s=s.to(tl.bfloat16).to(tl.float32)
        if K==3:
            scale=tl.maximum(tl.max(tl.abs(s),1),1.e-20)/127.
            s=tl.extra.cuda.libdevice.rint(s/scale[:,None])*scale[:,None]
        if K==4:
            if (t+1)%16==0:
                s=s.to(tl.float16).to(tl.float32)
    tl.store(END+loc,s,col[None,:]<N)


def suffix(m,q,buf,kind,ids,num):
    hidden=m.embedding[ids]
    out=[]
    k=['f32','f16','b16','i8','period','once'].index(kind)
    for i,(l,carr) in enumerate(zip(m.layers,buf)):
        w,n,h=l.width,l.rank,l.heads
        raw=l.projection(rms(hidden,l.gamma),'w_in',l.effective('w_in',2*w))
        z,x,dt=raw.split((w,w+2*n,h),-1)
        stream=torch.cat([carr.conv,x.transpose(1,2)],-1)
        weight=l.effective('w_conv',w)
        bias=l.effective('conv_bias',w)
        if k in (1,2,3,4):
            # Quantize only past B,C. Current token reaches the convolution before storage.
            previous=stream[:,w:].to(convtype('f16' if k==4 else kind)).float()
            rounded=torch.cat([stream[:,:w],previous],1)
            val=bias[None,:,None]+stream[:,:,3:]*weight[:,0,3][None,:,None]
            for j in range(3):
                hist=rounded[:,:,j:j+ids.size(1)]
                if k==4:
                    idx=torch.arange(ids.size(1),device=ids.device)
                    hist=torch.where((idx%16<3-j)[None,None,:],hist,stream[:,:,j:j+ids.size(1)])
                val=val+hist*weight[:,0,j][None,:,None]
        else:
            val=F.conv1d(stream,weight,bias,groups=w+2*n)
        u,b,c=F.silu(val.transpose(1,2)).split((w,n,n),-1)
        if q is not None:
            b,c=b@q[i],c@q[i]
        u=u.unflatten(-1,(h,l.head_dim))
        dt=F.softplus(dt+l.dt_bias)
        decay=(-dt*l.a.exp()).exp()
        x=(u*dt.unsqueeze(-1)).contiguous()
        y=torch.empty_like(x)
        st=carr.state.contiguous()
        end=torch.empty_like(st)
        rank=b.size(-1)
        scan[(len(ids)*h,l.head_dim//8)](st,x,b.contiguous(),c.contiguous(),decay.contiguous(),
                  y,end,ids.size(1),h,l.head_dim,rank,triton.next_power_of_2(rank),8,k)
        y=(y+u*l.d.reshape(1,1,h,-1)).flatten(-2)
        hidden=hidden+l.projection(rms(y*F.silu(z),l.gate_gamma),'w_out',l.w_out)
        out.append(Cache(stream[:,:,-3:].contiguous(),end))
    return F.linear(rms(hidden[:,-num:],m.final_gamma),m.embedding),out


def compare(a,b):
    g=[fp32_distance(u,v) for u,v in zip(a,b)]
    return dict(n=len(g),fail=sum(not passes(x) for x in g),peak=max(x['max_abs'] for x in g),
                rel=max(x['relative_l2'] for x in g),logits=int(passes(g[0])))


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    tok=CachedTokenizer(a.tok)
    m,q=load(a)
    rows=[]
    modes=['f32','f16','i8']
    gaps=[(32,'base')]
    n,seed=8,162401
    if a.mode=='series':
        gaps=[(32,'base'),(128,'same'),(512,'update'),(2048,'base')]
        n,seed=1,162301
        modes=['f32','f16','once','period','b16','i8'] if a.role.endswith('full') else ['f32','f16']
    elif a.mode=='audit':
        modes=['f32','f16','once','period','b16','i8']
        n,seed=1,162101
    for field in ['color','number']:
        for gap,style in gaps:
            for lo in range(0,n,2):
                h,x,tgt=inputs(tok,field,seed,lo,min(n,2),gap,style)
                x=torch.cat([x,tgt[:,:-1]],1)
                _,cache=cached_forward(m,h,bases=q)
                for k in modes:
                    kind='f16' if k in ('once','period') else k
                    v=slots(m,cache,kind)
                    raw=unpack(v)
                    y,st=suffix(m,q,raw,k,x,tgt.size(1))
                    g=None
                    if k=='f32' and not lo:
                        z,ref=cached_forward(m,x,cache,bases=q)
                        g=compare([y[:,-1]]+[getattr(u,j) for u in st for j in ('conv','state')],
                                  [z]+[getattr(u,j) for u in ref for j in ('conv','state')])
                        del ref
                    ps=y.log_softmax(-1).gather(-1,tgt.unsqueeze(-1)).mean(1).reshape(-1,4,2)
                    eq=None
                    if a.mode=='audit':
                        e=Engine(m,q,cache,'f32' if k in ('period','once') else kind)
                        e.reset(raw if k in ('once','period') else cache)
                        pred=[]
                        for j,idx in enumerate(x.T):
                            logits=e(idx)
                            if j>=x.size(1)-tgt.size(1):pred.append(logits.clone())
                            if k=='period' and (j+1)%16==0:e.roundtrip()
                        eq=compare([y],[torch.stack(pred,1)])
                        del e
                    rows.append(dict(field=field,k=k,gap=gap,style=style,lo=lo,s=ps.tolist(),
                                     cost=costs(v),g=g,eq=eq))
                    if not lo:print(field,k,gap,g,eq,flush=True)
                    del v,y,st,raw
                del cache
    save(a,t,dict(rows=rows,n=n,seed=seed,weights=sizes(list(m.buffers())+list(m.parameters())),
                  basis_bytes=sizes(q or []),reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
