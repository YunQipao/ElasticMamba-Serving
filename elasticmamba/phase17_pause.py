"""Conditional lifecycle diagnostic. One process, no serving/speed claim."""
import time
import torch
from .phase15_binding import setup, save
from .phase16_profile import external
from .phase17_engine import build, Session, sizes, quantize, unpack
from .phase17_text import cohort


def freeze(e,k):
    return [(c.clone(), *(quantize(s.float(),k) if k!='copy' else (s.clone(),)))
            for c,s in e.cache.key_value_memory_dict.values()]


def resume(e,k,pack):
    for (c,s),(d,*b) in zip(e.cache.key_value_memory_dict.values(),pack):
        c.copy_(d)
        s.copy_(b[0] if k=='copy' else unpack(k,*b))


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def suffix(e,x,start,ref):
    lp=[]
    for j in range(start,start+32):
        lp.append(e(x[:,j]).log_softmax(-1))
    lp=torch.stack(lp,1)
    if ref is None:
        return lp
    return dict(kl=(ref.exp()*(ref-lp)).sum(-1).mean(1).tolist(),
        agreement=(ref.argmax(-1)==lp.argmax(-1)).float().mean(1).tolist(),exact=torch.equal(ref,lp))


@torch.inference_mode()
def main():
    a=setup()
    tic=time.monotonic()
    model,info=build(a)
    assert all(g['pass'] for g in info['gates'])
    check=[external()]
    x,docs,digest=cohort(a,True)
    e=Session(model,'f16',len(x))
    gate=e.gate(steps=33)
    assert gate['finite'] and not gate['restart'] and not gate['neq']
    rows=[]
    for start in (128,2048):
        h=x[:,:start].contiguous()
        e.reset(h)
        ref=suffix(e,x,start,None)
        for k in ('copy','i8','i4'):
            check.append(external())
            assert not any(check)
            series=[]
            for i in range(4):
                t=clock()
                e.reset(h)
                u=clock()
                payload=freeze(e,k)
                v=clock()
                # No old data can help if even one cache component is omitted.
                for block in e.cache.key_value_memory_dict.values():
                    for dst in block:
                        dst.fill_(float('nan'))
                b=clock()
                resume(e,k,payload)
                c=clock()
                series.append([1000*(u-t),1000*(v-u),1000*(c-b)])
                size=sizes([v for row in payload for v in row])
                del payload
            stats=suffix(e,x,start,ref)
            assert k!='copy' or stats['exact']
            rows.append(dict(k=k,gate=gate,cost=e.cost,prefix=start,cold_bytes=size//len(h),
                         ms=series,**stats))
            print(start,k,size//len(h),flush=True)
        del ref
    check.append(external())
    assert not any(check)
    save(a,tic,dict(**info,rows=rows,docs=docs,digest=digest,contenders=check,
                        reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
