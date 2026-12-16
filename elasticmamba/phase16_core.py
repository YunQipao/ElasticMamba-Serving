"""Persistent compact slots. No FP32 residual. One group, pre-store SSM read."""
import torch
import torch.nn.functional as F
from .phase5_reference import rms
from .phase7_cache import Cache


def encode(s, kind):
    if kind=='i8':
        scale=s.abs().amax(-1,keepdim=True).clamp_min(1e-20)/127.
        return ((s/scale).round().clamp(-127,127).to(torch.int8),scale)
    if kind=='e4':
        return (s.clamp(-448.,448.).to(torch.float8_e4m3fn),)
    return (s.to(dict(f32=torch.float32,f16=torch.float16,b16=torch.bfloat16)[kind]),)


def decode(v):
    return v[0].float() if len(v)==1 else v[0].float()*v[1]


def convtype(kind):
    return dict(f32=torch.float32,b16=torch.bfloat16).get(kind,torch.float16)


def slots(model,cache,kind):
    out=[]
    for l,u in zip(model.layers,cache):
        w=l.width
        a=[u.conv[:,:w],u.conv[:,w:].to(convtype(kind)),*encode(u.state,kind)]
        out.append(tuple(v.clone(memory_format=torch.contiguous_format) for v in a))
    return out


def unpack(buf):
    return [Cache(torch.cat([v[0],v[1].float()],1),decode(v[2:])) for v in buf]


def costs(buf):
    stores={}
    sizes=[0]*4
    for row in buf:
        for j,x in enumerate(row):
            st=x.untyped_storage()
            assert st.nbytes()==x.numel()*x.element_size() and st.data_ptr() not in stores
            stores[st.data_ptr()]=True
            sizes[j]+=st.nbytes()
    return [v//len(buf[0][0]) for v in sizes]


def step(m,q,buf,kind,ids,official=False):
    hidden=m.embedding[ids]
    for i,(l,v) in enumerate(zip(m.layers,buf)):
        w,n,h=l.width,l.rank,l.heads
        raw=l.projection(rms(hidden,l.gamma),'w_in',l.effective('w_in',2*w))
        z,x,dt=raw.split((w,w+2*n,h),-1)
        stream=torch.cat((torch.cat([v[0],v[1].float()],1),x.unsqueeze(-1)),2)
        u,b,c=F.silu(F.conv1d(stream,l.effective('w_conv',w),l.effective('conv_bias',w),
                              groups=w+2*n).squeeze(-1)).split((w,n,n),-1)
        v[0].copy_(stream[:,:w,1:])
        v[1].copy_(stream[:,w:,1:])
        if q is not None:
            b,c=b@q[i],c@q[i]
        dt=F.softplus(dt+l.dt_bias)
        decay=(-dt*l.a.exp()).exp()
        u=u.unflatten(-1,(h,l.head_dim))
        if official:
            from mamba_ssm.ops.triton.selective_state_update import selective_state_update
            assert kind in ('f32','f16','b16')
            a=(-l.a.exp()).reshape(h,1,1).expand(h,l.head_dim,b.size(1))
            # The installed tie_hdim dispatch unconditionally checks bias stride.
            # dt already includes bias + softplus, D is added in FP32 below.
            zero=dt.new_zeros(h,1).expand(h,l.head_dim)
            read=selective_state_update(v[2],u,dt.unsqueeze(-1).expand_as(u),a,b[:,None],c[:,None],
                                        D=zero,dt_bias=zero)
        else:
            write=u*dt.unsqueeze(-1)
            s=decay[:,:,None,None]*decode(v[2:])+write.unsqueeze(-1)*b[:,None,None,:]
            for target,val in zip(v[2:],encode(s,kind)):
                target.copy_(val)
            read=(s*c[:,None,None,:]).sum(-1)
        y=(read+u*l.d.reshape(1,h,-1)).flatten(-2)
        hidden=hidden+l.projection(rms(y*F.silu(z),l.gate_gamma),'w_out',l.w_out)
    return F.linear(rms(hidden,m.final_gamma),m.embedding)


class Engine:
    def __init__(self,m,q,cache,kind,official=False):
        self.m,self.q,self.kind=m,q,kind
        self.buf=slots(m,cache,kind)
        self.ids=torch.zeros(len(cache[0].state),device=m.embedding.device,dtype=torch.long)
        self.cost=costs(self.buf)
        self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                step(m,q,self.buf,kind,self.ids,official)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(self.graph):
            self.y=step(m,q,self.buf,kind,self.ids,official)
        self.reset(cache)

    def reset(self,cache):
        for l,v,u in zip(self.m.layers,self.buf,cache):
            v[0].copy_(u.conv[:,:l.width])
            v[1].copy_(u.conv[:,l.width:])
            for dest,src in zip(v[2:],encode(u.state,self.kind)):
                dest.copy_(src)

    def __call__(self,ids):
        self.ids.copy_(ids)
        self.graph.replay()
        return self.y

    def roundtrip(self):
        assert self.kind=='f32'
        for row in self.buf:
            for v in row[1:]:
                v.copy_(v.half())
