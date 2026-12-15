"""D4. Same-model read interventions. No test labels used in layer selection."""
import random
import time

import torch
from torch.nn import functional as F

from .phase14_pairs import CachedTokenizer, make_case, model, twin
from .phase13_transfer import setup, save
from .phase5_reference import recurrence, rms
from .phase7_cache import cached_forward
from .checkpoint_gate import passes, fp32_distance

PATHS = ('target','rival','decay','readT','readR','binding','unrelated','noise')


def histories(r):
    late=r['late']
    key=late.copy()
    start,stop=r['keys'][-1]
    # Change just one differing ID token without changing the value or position.
    alt=late[slice(*r['keys'][0])]
    segment=late[start:stop]
    for i,(a,b) in enumerate(zip(reversed(segment),reversed(alt)),1):
        if a!=b and segment[:-i]+[b]+segment[len(segment)-i+1:]!=r['Q']:
            key[stop-i]=b
            break
    assert key!=late
    other=late.copy()
    j=r['loc'][1]
    other[j:j+len(r['c'])]=r['c']
    return [x+r['Q'] for x in (late,r['early'],r['neutral'],twin(r,late),key,other)]


def directions(t,r):
    # t.x already contains dt. Use the receiver's cumulative attenuation for every donor.
    g=t.log_a[0].double().cumsum(0)
    def part(j,src=0,reader=0,power=1.):
        w=slice(j,j+4)
        a=((g[-1]-g[w])*power).exp().float()
        v=(t.b[src,w]*t.c[reader,-1]).sum(-1)
        return (t.x[src,w]*a[:,:,None]*v[:,None,None]).sum(0)
    j,k,z=r['j'],r['loc'][-1],r['loc'][1]
    a,b=part(j),part(k)
    return torch.stack([a-part(j,3),part(k,2)-b,part(j,power=.5)-a,
                        part(j,reader=2)-a,part(k,reader=2)-b,part(k,4)-b,
                        part(z,5)-part(z)])


def masks(count,top):
    fixed=lambda k: list(range(count//k-1,count,count//k))
    return dict(eq4=fixed(4),rand4=sorted(random.Random(144102).sample(range(count),4)),
                cal4=top,eq8=fixed(8),eq16=fixed(16),all=fixed(count))


def patches(delta,groups):
    # [layers, directions, heads, channels]
    rng=torch.randn_like(delta[:,:1])
    d=torch.cat([delta,rng],1)
    norms=d.flatten(2).norm(dim=2)
    unit=norms[:,1].median()*.5
    out=[d.new_zeros((3,len(d),*d.shape[2:]))]
    tags=['noop','early','neutral']
    d=d/norms.clamp_min(1e-20)[:,:,None,None]
    for label,ids in groups.items():
        for policy,scale in [('total',2/len(ids)**.5),('layer',1.)]:
            mask=d.new_zeros(len(d))
            mask[ids]=1
            out.append((d*(unit*scale*mask)[:,None,None,None]).transpose(0,1))
            tags.extend(label+'.'+policy+'.'+k for k in PATHS)
    return torch.cat(out),tags,norms,unit


def replay(m,bases,cache,token,y,edits):
    # Adapted from phase7_cache.cached_forward. Only the last query position
    # is intervened on. Subsequent answer tokens use the resulting trajectory.
    n=len(y[0])
    device=edits.device
    count=len(edits)
    labels=torch.tensor(y,device=device)
    inputs=torch.cat([labels.new_full((2,1),token),labels[:,:-1]],1)
    nb=2 if n>1 else 1
    h=m.embedding[inputs[:nb].repeat(count,1)]
    index=labels.new_zeros(count)
    index[:3]=torch.arange(3,device=device)
    index=index.repeat_interleave(nb)
    for i,l in enumerate(m.layers):
        w,r,k=l.width,l.rank,l.heads
        z,x,dt=l.projection(rms(h,l.gamma),'w_in',l.effective('w_in',2*w)).split((w,w+2*r,k),-1)
        stream=torch.cat([cache[i].conv[index],x.transpose(1,2)],-1)
        v=F.silu(F.conv1d(stream,l.effective('w_conv',w),l.effective('conv_bias',w),
                          groups=w+2*r).transpose(1,2))
        u,b,c=v.split((w,r,r),-1)
        if bases is not None:
            b,c=b@bases[i],c@bases[i]
        u=u.unflatten(-1,(k,l.head_dim))
        dt=F.softplus(dt+l.dt_bias)
        # The incoming state is unchanged. Avoid materializing a full
        # history copy for every intervention. Add its exact read response.
        out,_=recurrence(u*dt[...,None],b,c,-dt*l.a.exp())
        read=torch.einsum('bhpn,btn->bhtp',cache[i].state[index],c)
        out += read.transpose(1,2)*(-dt*l.a.exp()).cumsum(1).exp()[...,None]
        out[:,0]+=edits[:,i].repeat_interleave(nb,0)
        inner=(out+u*l.d.reshape(1,1,k,-1)).flatten(-2)
        h=h+l.projection(rms(inner*F.silu(z),l.gate_gamma),'w_out',l.w_out)
    logits=F.linear(rms(h,m.final_gamma),m.embedding).reshape(count,nb,n,-1)
    scores=logits.log_softmax(-1).expand(-1,2,-1,-1).gather(
        -1,labels[None,:,:,None].expand(count,-1,-1,-1)).squeeze(-1).mean(-1)
    return scores,logits[:3,0,0]


def probe(m,q,r,groups,device):
    ids=torch.tensor(histories(r),device=device)
    data={}
    def capture(t,i):
        if groups is None:
            out,_=recurrence(t.x[:3],t.b[:3],t.c[:3],t.log_a[:3])
            data[i]=(out[0,-1]-out[2,-1]).norm()
        else:
            data[i]=directions(t,r)
    ref=m(ids,bases=q,positions=ids.new_full((len(ids),),ids.shape[1]-1),
          observed={i:lambda t,i=i:capture(t,i) for i in range(len(m.layers))})
    d=torch.stack(list(data.values()))
    if groups is None:
        return d
    edits,names,norms,unit=patches(d,groups)
    _,cache=cached_forward(m,ids[:3,:-1],bases=q)
    values,first=replay(m,q,cache,r['Q'][-1],[r['a'],r['b']],edits)
    gate=[fp32_distance(x,y) for x,y in zip(first,ref[:3])]
    return dict(i=r['i'],task=r['task'],passed=all(map(passes,gate)),
                rel=max(x['relative_l2'] for x in gate),absolute=max(x['max_abs'] for x in gate),
                unit=float(unit),norms=norms.tolist(),energy=edits.flatten(1).square().sum(1).tolist(),
                scores=values.tolist()),names


@torch.inference_mode()
def main():
    start=time.monotonic()
    a=setup()
    m,q=model(a)
    tok=CachedTokenizer(a.tok)
    torch.manual_seed(144202)
    cal=torch.stack([probe(m,q,make_case(tok,t,i,144101),None,a.device)
                     for t in ('color','number') for i in range(8)]).mean(0)
    groups=masks(len(m.layers),sorted(cal.topk(4).indices.tolist()))
    print('cal',groups['cal4'],flush=True)
    out=[]
    for task,n in [('color',48),('number',48),('relation',16)]:
        for i in range(n):
            row,tags=probe(m,q,make_case(tok,task,i,144201),groups,a.device)
            out.append(row)
            if i%8==7:
                print(task,i+1,sum(r['passed'] for r in out),time.monotonic()-start,flush=True)
    save(a,start,dict(seed=144201,cal=cal.tolist(),groups=groups,labels=tags,rows=out))


if __name__=='__main__':
    main()
