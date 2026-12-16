"""Frozen-feature tests. Software stochastic rounding, no deployment kernel."""
import time
import json
import torch
from .phase15_binding import setup, load, save
from .phase7_cache import cached_forward
from .phase16_core import encode,decode
from .phase7_native_language import sha256


def sr(x):
    z=x.half()
    toward=torch.where(x>z,torch.full_like(z,float('inf')),torch.full_like(z,-float('inf')))
    other=torch.nextafter(z,toward).float()
    p=((x-z.float())/(other-z.float())).clamp(0,1)
    return torch.where(torch.rand_like(x)<p,other,z.float())


def rms(x):
    return x.square().mean((0,2)).sqrt()


def diagnostics(features,basis,layer,split):
    x,b,c,g=features
    x=x[:,:,:,:4].contiguous()
    basis=basis[:,:64].contiguous()
    initial=x.new_zeros(len(x),x.shape[2],4,128)
    for t in range(32):
        initial=initial*g[:,t,:,None,None].exp()+x[:,t,:,:,None]*b[:,t,None,None,:]
    result=[]
    for k in ['once','f16','sr','b16','i8','proj','joint']:
        torch.cuda.synchronize()
        tic=time.monotonic()
        low=k in ('proj','joint')
        def quant(z):
            if k=='sr':return sr(z)
            if k=='proj':return z
            return decode(encode(z,'f16' if k in ('joint','once') else k))
        def lift(z):return z@basis.T if low else z
        f=initial
        s=quant(f@basis if low else f)
        e=lift(s)-f
        var=e.square()
        boundary=e
        for t in range(32,96):
            a=g[:,t,:,None,None].exp()
            inc=x[:,t,:,:,None]*b[:,t,None,None,:]
            f=a*f+inc
            iw=inc@basis if low else inc
            pre=a*s+iw
            s=pre if k=='once' else quant(pre)
            inj=lift(iw)-inc+lift(s-pre)
            e=e*a+inj
            var=var*a.square()+inj.square()
            boundary=boundary*a
            if t in (63,95):
                rd=c[:,t,None,None,:]
                actual=lift(s)-f
                read=(actual*rd).sum(-1)
                # Per-head calibration features. Spectrum of pooled write/read transfer,
                # a finite sample proxy, not the official BASS Hankel singular values.
                retention=g[:,32:t+1].sum(1).exp()
                vals=dict(read=rms(read),ret=retention.mean(0),boundary=rms((boundary*rd).sum(-1)),
                          state=rms(f.norm(dim=-1)),error=rms(actual.norm(dim=-1)),
                          pred=(var*rd.square()).sum(-1).mean((0,2)).sqrt())
                if k=='once':
                    block=f.transpose(0,1).flatten(1,2)
                    vals['sv']=torch.linalg.svdvals(block)[:,0]
                    obs=c[:,:t+1].flatten(0,1)
                    sv=torch.linalg.svdvals(block@obs.T)
                    vals['tail']=sv[:,32:].norm(dim=-1)
                result.append(dict(split=split,layer=layer,k=k,n=t-31,**{name:v.tolist() for name,v in vals.items()},
                                   residual=float((actual-e).abs().max()),
                                   read_residual=float((read-(e*rd).sum(-1)).abs().max())))
        torch.cuda.synchronize()
        result[-1]['seconds']=time.monotonic()-tic
    return result


@torch.inference_mode()
def main():
    a=setup()
    tic=time.monotonic()
    m,q=load(a)
    assert q is None
    data=json.loads(a.fixture.read_bytes())
    rows=[]
    for split in ('discovery','eval'):
        raw=data['language_'+split][:16]
        layers=[0,23,47]
        blocks=[]
        for j in range(0,16,4):
            tr={}
            ids=torch.tensor([x[2][:96] for x in raw[j:j+4]],device=a.device)
            cached_forward(m,ids,bases=q,capture_trace=tr)
            blocks.append({i:tr[i] for i in layers})
            del tr
        for i in layers:
            features=[torch.cat(x,0) for x in zip(*(z[i] for z in blocks))]
            rows.extend(diagnostics(features,a.builder.bases[i],i,split))
            print(split,i,flush=True)
    x=torch.full((262144,),1+2**-12,device=a.device)
    test=sr(x)
    assert test.min()==1 and test.max()==1+2**-10
    frac=float((test>1).float().mean())
    assert abs(frac-.25)<.005
    save(a,tic,dict(rows=rows,data=sha256(a.fixture),seed=a.seed,up=frac))


if __name__=='__main__':
    main()
