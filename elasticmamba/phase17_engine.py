"""Fixed checkpoint Packed execution. Four FP32 convolution slots throughout."""
import gc
import sys
import time
import torch
from causal_conv1d import causal_conv1d_update
from .phase15_binding import load
from .phase16_run import sizes
from .phase12_packed import (prepare,Layout,Order,build_native,packed_variant,
                             projected_tier,compare_reference)
from .cuda_screen import cache_for,request,compare_values,snapshot
from .phase7_native_language import sha256


def quantize(t,k):
    if k=='tern':
        rows=t.unflatten(-1,(-1,64))
        step=(1.5*rows.abs().mean(-1)).half().clamp_min(2**-24)
        w=((rows/step.float()[...,None]).round().clamp(-1,1).flatten(-2)+1).to(torch.uint8)
        return (w[...,::4]|(w[...,1::4]<<2)|(w[...,2::4]<<4)|(w[...,3::4]<<6),step)
    if k=='i2':
        v=t.amin(-1,keepdim=True).half()
        step=((t.amax(-1,keepdim=True)-v.float())/3).half().clamp_min(2**-24)
        w=((t-v.float())/step.float()).round().clamp(0,3).to(torch.uint8)
        return (w[...,::4]|(w[...,1::4]<<2)|(w[...,2::4]<<4)|(w[...,3::4]<<6),step,v)
    if k=='e4':
        return (t.clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8),)
    qmax={'i4':7,'i8':127}[k]
    scale=t.abs().amax(-1,keepdim=True).clamp_min(1.e-24)/qmax
    codes=(t/scale).round().clamp(-qmax,qmax).to(torch.int8)
    if k=='i4':
        u=(codes+8).to(torch.uint8)
        codes=u[...,::2] | (u[...,1::2]<<4)
    return codes,scale


def unpack(k,codes,scale=None,v=None):
    if k=='tern':
        raw=torch.stack([(codes>>n)&3 for n in [0,2,4,6]],-1).flatten(-2)
        return ((raw.float().unflatten(-1,(-1,64))-1)*scale.float()[...,None]).flatten(-2)
    if k=='i2':
        raw=torch.stack([(codes>>n)&3 for n in [0,2,4,6]],-1).flatten(-2)
        return raw*scale.float()+v.float()
    if k=='e4':
        return codes.view(torch.float8_e4m3fn).float()
    if k=='i4':
        codes=torch.stack([codes&15,codes>>4],-1).flatten(-2).to(torch.int8)-8
    return codes*scale


TYPES={'f32':torch.float32,'f16':torch.float16,'bf':torch.bfloat16}


def family(base):
    class Tier(base):
        kind='f32'

        def allocate(self,hidden):
            conv,s=super().allocate(hidden)
            if self.kind=='rp':
                from .phase17_rptest import buffers
                return (conv,s.half(),*buffers(s,self.groups))
            if self.kind in TYPES:
                return conv,s.to(TYPES[self.kind])
            if self.kind.startswith('sq'):
                from statequant import Quantizer
                from statequant.kernels import PackedMamba2State
                st=PackedMamba2State(s,Quantizer(int(self.kind[2]),'k',16 if self.kind.endswith('g') else (128 if self.kind.endswith('r') else 32)),
                                     m=int(self.kind[3:].rstrip('gr')),hv=self.nheads,hk=self.groups,
                                     buffer_bits=8,out_dtype=torch.float32)
                # Only the cache owns this session. No hidden fp32 S copy.
                conv._window=st
                return (conv,*st.T.values(),st.O)
            return (conv,*quantize(s,self.kind))

        def prefill(self,h,conv,*parts):
            if self.kind=='rp':
                for v in parts[1:]:
                    v.zero_()
                return super().prefill(h,conv,parts[0])
            if self.kind in TYPES:
                return super().prefill(h,conv,*parts)
            s=h.new_empty(len(h),self.nheads,self.headdim,getattr(self,'rank',self.d_state))
            y=super().prefill(h,conv,s)
            if self.kind.startswith('sq'):
                conv._window.load(s)
                conv._window.O.zero_()
            else:
                for dst,v in zip(parts,quantize(s,self.kind)):
                    dst.copy_(v)
            return y

        def step(self,h,conv,*parts):
            if self.kind=='rp':
                from .phase17_rptest import update
                z,raw,dt=self._project(h[:,0])
                x,b,c=self._split_conv(causal_conv1d_update(raw,conv,self.conv_weight,
                                                            self.conv_bias,self.activation))
                y=update(parts[0],x,dt,self.A,b,c,self.D,self.dt_bias,parts[1:])
                return self._readout(y.flatten(-2),z).unsqueeze(1)
            if self.kind in TYPES:
                return super().step(h,conv,*parts)
            if self.kind.startswith('sq'):
                z,raw,dt=self._project(h[:,0])
                x,b,c=self._split_conv(causal_conv1d_update(raw,conv,self.conv_weight,
                                                            self.conv_bias,self.activation))
                y=conv._window.step(x.contiguous(),dt.contiguous(),b.contiguous(),c.contiguous(),
                                    self.A,self.D,self.dt_bias,True)
                return self._readout(y.reshape(len(h),-1),z).unsqueeze(1)
            s=unpack(self.kind,*parts)
            y=super().step(h,conv,s)
            for dst,v in zip(parts,quantize(s,self.kind)):
                dst.copy_(v)
            return y
    return Tier


def build(a):
    sys.path.insert(0,str(a.history))
    from phase3b0r_packed import PackedMixer
    m,q=load(a)
    del a.builder
    base,source=prepare(a.model)
    shapes=[Layout(source.heads,source.head_dim,source.groups,l.rank) for l in m.layers]
    order=Order((tuple(range(source.heads)),),(tuple(range(source.state_dim)),))
    model=base if m.layers[0].rank==128 else build_native(base,source,shapes,[order]*len(shapes))
    for i,(target,l) in enumerate(zip(model.backbone.layers,m.layers)):
        target.mixer.in_proj.weight.copy_(l.w_in)
        target.mixer.conv1d.weight.copy_(l.w_conv)
        target.mixer.conv1d.bias.copy_(l.conv_bias)
        if q is not None:
            target.mixer.register_buffer('phase10_basis',q[i])
    del base
    fp=packed_variant(model,family(PackedMixer if q is None else projected_tier(PackedMixer)))
    sample=torch.randint(1009,(2,37),generator=torch.Generator().manual_seed(10451)).cuda()
    gates=[]
    for n,split in [(17,12),(37,29)]:
        z=sample[:,:n]
        gates.append(compare_reference(fp,m,q,z,split))
        if q is None:
            gates.append(compare_values(request(fp,z,split),request(model,z,split)))
    print('Reference', [v['pass'] for v in gates],flush=True)
    del model,m
    gc.collect()
    torch.cuda.empty_cache()
    return fp,dict(gates=gates,basis_bytes=sizes(q or []),
                   packed=sha256(a.history/'phase3b0r_packed.py'),
                   unique=sizes(list(fp.parameters())+list(fp.buffers())))


def select(model,k):
    for i,layer in enumerate(model.backbone.layers):
        layer.mixer.tier.kind=k if isinstance(k,str) else k[i]


class Session:
    def __init__(self,m,k,b):
        select(m,k)
        self.m=m
        self.cache=cache_for(m,b,16384)
        bufs=list(self.cache.key_value_memory_dict.values())
        flat=[v for group in bufs for v in group]
        self.cost=dict(total=sizes(flat)//b,parts=[sizes(z)//b for z in zip(*bufs)])
        self.x=torch.ones(b,1,dtype=torch.long,device='cuda')
        self.cache.seqlen_offset=1
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.call(self.x)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y=self.call(self.x)

    def call(self,x):
        return self.m(x,inference_params=self.cache,num_last_tokens=1).logits[:,0]

    def reset(self,h):
        self.cache.seqlen_offset=0
        y=self.call(h.contiguous())
        self.cache.seqlen_offset=h.size(1)
        return y

    def __call__(self,x):
        self.x.copy_(x.view(-1,1))
        self.graph.replay()
        return self.y

    def gate(self,steps=12):
        z=torch.randint(1009,(len(self.x),17+steps),generator=torch.Generator().manual_seed(17101)).cuda()
        def run(graph):
            self.reset(z[:,:17])
            ys=[]
            for v in z[:,17:].T:
                ys.append((self(v) if graph else self.call(v[:,None].contiguous())).clone())
            return [torch.stack(ys)]+[v for block in snapshot(self.cache) for v in block]
        a,b=run(False),run(True)
        c=run(True)
        diff=[int(not torch.equal(x,y)) for x,y in zip(a,b)]
        return dict(n=len(a),neq=sum(diff),logits=diff[0],restart=sum(
            int(not torch.equal(x,y)) for x,y in zip(b,c)),finite=bool(torch.isfinite(b[0]).all()))
