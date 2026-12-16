"""One-site terminal read interventions. Not persistent edits or a serving path."""
import time
import json
import torch
import torch.nn.functional as F
from .phase15_binding import setup, load, save
from .phase7_cache import cached_forward
from .phase5_reference import rms
from .checkpoint_gate import passes, fp32_distance


def differences(x,b,c,g,q):
    x=x[:,:,:,:4]
    f=x.new_zeros(len(x),x.size(2),4,128)
    for t in range(x.size(1)):
        a=g[:,t,:,None,None].exp()
        w=x[:,t,:,:,None]*b[:,t,None,None,:]
        f=f*a+w
        if t==31:
            half=f.half().float()
        if t>=32:
            half=(half*a+w).half().float()
    read=c[:,-1,None,None,:]
    return [((v-f)*read).sum(-1) for v in (half,f@q@q.T)]


def terminal(m,ids,cache,edits):
    # Two identical reference lanes, then one arm per layer/head/storage combination.
    batch=len(ids)
    count=2+2*3*32
    hidden=m.embedding[ids][:,None,:].expand(-1,count,-1)
    for i,(l,st) in enumerate(zip(m.layers,cache)):
        w,n,h=l.width,l.rank,l.heads
        z,x,dt=F.linear(rms(hidden,l.gamma),l.w_in).split((w,w+2*n,h),-1)
        base=(st.conv*l.w_conv[:,0,:3]).sum(-1)+l.conv_bias
        val=F.silu(base[:,None]+x*l.w_conv[:,0,3])
        u,b,c=val.split((w,n,n),-1)
        dt=F.softplus(dt+l.dt_bias)
        u=u.unflatten(-1,(h,l.head_dim))
        read=(c@st.state.flatten(1,2).transpose(1,2)).unflatten(-1,(h,l.head_dim))
        y=read*(-dt*l.a.exp()).exp()[...,None]+(u*dt[...,None])*(b*c).sum(-1)[:,:,None,None]
        if i in edits:
            start=2+list(edits).index(i)*64
            idx=torch.arange(h,device=ids.device)
            for j,v in enumerate(edits[i]):
                y[:,start+j*h+idx,idx,:4]+=v
        y=(y+u*l.d.reshape(1,1,h,-1)).flatten(-2)
        hidden=hidden+F.linear(rms(y*F.silu(z),l.gate_gamma),l.w_out)
    return F.linear(rms(hidden,m.final_gamma),m.embedding)


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,q=load(a)
    data=json.loads(a.fixture.read_bytes())['language_eval'][:16]
    rows=[]
    for length in [64,96]:
        for j in range(0,len(data),2):
            batch=[r[2][:length+1] for r in data[j:j+2] if len(r[2])>length]
            if not batch:continue
            seq=torch.tensor(batch,device=a.device)
            tr={}
            ref,_=cached_forward(m,seq[:,:-1],capture_trace=tr)
            del _
            edits={i:differences(*tr[i],a.builder.bases[i][:,:64]) for i in [0,23,47]}
            del tr
            _,cache=cached_forward(m,seq[:,:-2])
            logits=terminal(m,seq[:,-2],cache,edits)
            g=fp32_distance(logits[:,0],ref)
            zero=fp32_distance(logits[:,0],logits[:,1])
            vals=logits.double().log_softmax(-1).gather(-1,seq[:,-1,None,None].expand(-1,logits.size(1),1))
            z=(vals[:,:1]-vals[:,2:]).view(len(batch),3,2,32)
            rows.append(dict(n=length-32,i=j,delta=z.tolist(),g=g,zero=zero,ok=bool(passes(g) and passes(zero))))
            del logits,cache
            print(length,j,rows[-1]['ok'],flush=True)
    save(a,t,dict(rows=rows))


if __name__=='__main__':
    main()
