"""Same held tokens with different compression onset. Diagnostic extra states are charged."""
import time
import torch
from .phase15_binding import setup, save
from .phase17_engine import build, Session
from .phase17_text import cohort


def transfer(ref, dst, kind):
    # One checkpoint and layout. Never interchange native and full tensors.
    assert dst.m is ref.m
    for i,(c,s) in ref.cache.key_value_memory_dict.items():
        conv,*rest=dst.cache.key_value_memory_dict[i]
        conv.copy_(c)
        if kind=='f32':
            rest[0].copy_(s)
        else:
            conv._window.load(s)
            conv._window.O.zero_()


@torch.inference_mode()
def main():
    a=setup()
    tic=time.monotonic()
    m,info=build(a)
    k='sq48' if a.role.endswith('full') else 'sq88g'
    x,docs,digest=cohort(a,True,'validation' if '_N' in a.role else 'test')
    assert all(g['pass'] for g in info['gates'])
    rows=[]
    sessions={}
    for name,kind in [('continuous',k),('late',k),('copy','f32'),('reference','f32')]:
        e=Session(m,kind,len(x))
        gate=e.gate(steps=33)
        assert gate['finite'] and not gate['restart'] and not gate['neq']
        sessions[name]=e
        rows.append(dict(k=name,gate=gate,cost=e.cost))
    ref=sessions['reference']
    ref.reset(x[:,:32])
    transfer(ref,sessions['continuous'],k)
    # Decode is entirely captured. No Python-level dispatch between stored precisions.
    prev=0
    for stop in [2048,8192]:
        for j in range(prev,stop-128):
            ref(x[:,32+j])
            sessions['continuous'](x[:,32+j])
        transfer(ref,sessions['copy'],'f32')
        transfer(ref,sessions['late'],k)
        nll={key:[] for key in sessions}
        kl={key:[] for key in sessions}
        match=[]
        for j in range(stop-128,stop):
            token=x[:,32+j]
            target=x[:,33+j:34+j]
            lp={key:v(token).log_softmax(-1) for key,v in sessions.items()}
            baseline=lp['reference']
            match.append((sessions['copy'].y==ref.y).all())
            for key,y in lp.items():
                nll[key].append(-y.gather(1,target))
                kl[key].append((baseline.exp()*(baseline-y)).sum(-1))
        assert torch.stack(match).all()
        for i in ref.cache.key_value_memory_dict:
            assert all(torch.equal(a1,a2) for a1,a2 in zip(ref.cache.key_value_memory_dict[i],
                sessions['copy'].cache.key_value_memory_dict[i]))
        for key in sessions:
            rows.append(dict(k=key,end=stop,nll=torch.cat(nll[key],1).mean(1).tolist(),
                             kl=torch.stack(kl[key],1).mean(1).tolist(),copy_exact=True))
        print(k,stop,'copy and finite receipt',flush=True)
        prev=stop
    save(a,tic,dict(**info,rows=rows,docs=docs,digest=digest,method=k,
                    reserved=torch.cuda.max_memory_reserved()))


if __name__=='__main__':
    main()
