"""Frozen trajectory diagnostics. No learned predictor or inferred end-to-end causality."""
import time
import torch
from .phase15_binding import setup,load,save
from .phase7_cache import cached_forward
from .phase17_text import cohort
from .phase17_engine import quantize,unpack


def inspect(features,kind,n):
    x,b,c,g=features
    x=x[:,:,:,:4].contiguous()
    s=x.new_zeros(len(x),x.shape[2],4,b.size(-1))
    for i in range(32):
        s=s*g[:,i,:,None,None].exp()+x[:,i,:,:,None]*b[:,i,None,None,:]
    def rounding(z,old=None):
        if kind=='f16':
            return z.half().float()
        k='i8' if kind=='i8' else 'i4'
        if kind in ('sr','bdr','dither') and old is not None:
            scale=z.abs().amax(-1,keepdim=True).clamp_min(1.e-24)/7
            v=z/scale
            if kind=='bdr':
                q=v.round()
                delta=z-old
                fix=(((q*scale-old)*delta)<0)&(delta.abs()>.25*scale)
                q=q+torch.where(fix,delta.sign(),0.)
            else:
                u=torch.rand_like(z) if kind=='sr' else (phase+(i-32)*.6180339887498949).frac()
                q=(v+u).floor()
            return q.clamp(-7,7)*scale
        return unpack(k,*quantize(z,k))
    phase=torch.rand_like(s)
    low=rounding(s)
    old_err=torch.zeros_like(low)
    stats=[]
    red=lambda u:u.flatten(1).mean(1)
    for i in range(32,32+n):
        a=g[:,i,:,None,None].exp()
        dx=x[:,i,:,:,None]*b[:,i,None,None,:]
        projected=low*a+dx
        before=s
        s=s*a+dx
        saved=rounding(projected,low)
        delta=projected-low
        actual=saved-low
        err=saved-projected
        valid=red(delta.ne(0).float()).clamp_min(1.e-20)
        read=((projected-s)*c[:,i,None,None,:]).sum(-1)
        corr=red(err*old_err)/(red(err.square())*red(old_err.square())).sqrt().clamp_min(1.e-30)
        stats.append(torch.stack([red((actual.eq(0)&delta.ne(0)).float())/valid,
            red((actual*delta<0).float())/valid,red(a),red(err),corr,red(before.abs())/red(dx.abs()).clamp_min(1.e-20),
            red(((low-before)*a).square()).sqrt(),red(read.square()).sqrt(),red(err.square()).sqrt()],-1))
        old_err,low=err,saved
    return torch.stack(stats)


@torch.inference_mode()
def main():
    t=time.monotonic()
    a=setup()
    m,q=load(a)
    rows=[]
    for split in ['validation','test']:
        x,articles,digest=cohort(a,False,split)
        if split=='validation':
            x=x[:4]
        for j,block in enumerate(x.split(4)):
            tr={}
            n=128 if split=='validation' else 32
            cached_forward(m,block[:,:32+n],capture_trace=tr)
            for layer in (range(48) if split=='validation' else [0,23,47]):
                kinds=['f16','i8','i4','bdr','sr','dither'] if split=='validation' and layer in (0,23,47) else ['i4']
                for k in kinds:
                    steps=128 if split=='validation' and layer in (0,23,47) else 32
                    z=inspect(tr[layer],k,steps)
                    for begin,end in [(0,32)]+([(32,128)] if steps>32 else []):
                        stats=z[begin:end].mean(0)
                        stats[:,3]*=end-begin
                        if begin==0:
                            stats[:,4]=z[1:end,:,4].mean(0)
                        rows.append(dict(k=k,layer=layer,begin=begin,end=end,split=split,
                                         ix=j,metrics=stats.tolist(),digest=digest))
            print(split,j,flush=True)
    save(a,t,dict(rows=rows,seed=a.seed))


if __name__=='__main__':
    main()
