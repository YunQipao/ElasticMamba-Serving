"""Exploratory, same ring and equal state codes/scales across two different adapters."""
import time
import torch
from .phase15_binding import setup,save,CachedTokenizer
from .phase17_engine import build,Session
from .phase17_run import evaluate
from .phase17_text import cohort


@torch.inference_mode()
def main():
    a=setup()
    t=time.monotonic()
    m,info=build(a)
    independent=a.role.split('_')[1].startswith('N')
    k='sq48' if a.role.endswith('full') else 'sq88g'
    rows=[]
    assert all(v['pass'] for v in info['gates'])
    if not a.role.endswith('full'):
        b=16 if independent else 32
        e=Session(m,k,b)
        g=e.gate()
        assert g['finite'] and not g['neq'] and not g['restart']
        rows.append(dict(kind=k,gate=g,cost=e.cost,rows=evaluate(e,CachedTokenizer(a.tok),
                    171301 if independent else 171201,32 if independent else 96)))
        del e
        torch.cuda.empty_cache()
    x,docs,digest=cohort(a,True,'validation' if independent else 'test')
    e=Session(m,k,len(x))
    g=e.gate()
    assert g['finite'] and not g['neq'] and not g['restart']
    e.reset(x[:,:32])
    last=0
    for stop in (32,128,512,2048,4096,8192):
        nll=[]
        for i in range(last+32,stop+32):
            nll.append(-e(x[:,i]).log_softmax(-1).gather(1,x[:,i+1:i+2]))
        rows.append(dict(k=k,gate=g,cost=e.cost,start=last,end=stop,nll=torch.cat(nll,1).mean(1).tolist()))
        print(k,stop,sum(rows[-1]['nll'])/len(x),flush=True)
        last=stop
    save(a,t,dict(**info,rows=rows,docs=docs,digest=digest))


if __name__=='__main__':
    main()
